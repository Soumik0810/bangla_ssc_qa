import importlib.metadata
import json
import os
import math
import shutil
import time
from pathlib import Path
from .config import MODELS, location, read_json, write_json, model_source
from .data import split_rows
from .engine import load_base, training_example, PROMPT_VERSION
from .insights import tokenization_profile, training_takeaways

# Linear-layer names differ by architecture family: Qwen, Gemma, Llama and Mistral use separate
# projections; Phi-3/Phi-4 fuse query/key/value (qkv_proj) and gate/up (gate_up_proj).
LORA_TARGETS = {
    'standard': {'attention': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                 'all_linear': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']},
    'phi3': {'attention': ['qkv_proj', 'o_proj'],
             'all_linear': ['qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj']},
}


def last_checkpoint(run_id):
    """Newest complete checkpoint of a run (one whose trainer state was fully written), or None."""
    folder = location('runs', run_id) / 'checkpoints'
    done = [p for p in folder.glob('checkpoint-*') if (p / 'trainer_state.json').exists() and p.name[11:].isdigit()]
    return max(done, key=lambda p: int(p.name[11:])) if done else None


def read_curve(run_id):
    path = location('runs', run_id) / 'metrics.jsonl'
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line may be half-written while training is running
    return rows


def train(config, run_id, progress=None, resume=False):
    """Fine-tune one model. With resume=True, continue an interrupted run from its newest checkpoint."""
    import torch
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model_key, dataset = config['model'], config['dataset']
    targets = config.get('lora_targets', 'attention')
    family = MODELS[model_key].get('lora', 'standard')
    if targets not in LORA_TARGETS[family]:
        raise ValueError('lora_targets must be attention or all_linear')
    out = location('runs', run_id)
    checkpoint = None
    if resume:
        manifest = read_json(out / 'manifest.json')
        if manifest['status'] == 'completed':
            raise ValueError('This run already completed')
        checkpoint = last_checkpoint(run_id)
        if checkpoint is None:
            raise ValueError('No complete checkpoint to resume from. Start a new run instead.')
        step = int(checkpoint.name[11:])
        # Drop metrics logged after the checkpoint; training replays those steps.
        curve = [r for r in read_curve(run_id) if (r.get('step') or 0) <= step]
        (out / 'metrics.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in curve), encoding='utf-8')
        manifest.update(status='running', resumed_from_step=step, resumes=manifest.get('resumes', 0) + 1,
                        job=os.environ.get('BNQA_JOB_ID'))
        for k in ('error', 'finished'):
            manifest.pop(k, None)
    else:
        out.mkdir(parents=True, exist_ok=False)
        manifest = {'id': run_id, 'model': model_key, 'dataset': dataset, 'config': config, 'status': 'running',
                    'started': time.time(), 'weights_source': model_source(model_key), 'prompt_version': PROMPT_VERSION,
                    'job': os.environ.get('BNQA_JOB_ID'),
                    'lora_modules': LORA_TARGETS[family][targets],
                    'versions': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'peft', 'accelerate']},
                    'dataset_sha256': read_json(location('datasets', dataset) / 'manifest.json')['sha256']}
    write_json(out / 'manifest.json', manifest)
    version = manifest.get('prompt_version', 1)
    say = progress or (lambda s: None)
    start = time.perf_counter()
    try:
        set_seed(config.get('seed', 42))
        say(f'Loading {model_key} from {manifest["weights_source"]}')
        model, tok, dtype = load_base(model_key, config.get('quantization', 'none'), config.get('device', 'auto'))
        manifest['base_revision'] = getattr(model.config, '_commit_hash', None)
        if config.get('quantization') == '4bit':
            model = prepare_model_for_kbit_training(model)
        rank = config.get('rank', 8)
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank * 2, target_modules=LORA_TARGETS[family][targets],
                                                 lora_dropout=.05, bias='none', task_type='CAUSAL_LM'))
        model.config.use_cache = False
        model.enable_input_require_grads()
        manifest['trainable_parameters'], manifest['total_parameters'] = model.get_nb_trainable_parameters()
        maxlen = config.get('max_length', 1024)

        class QADataset(Dataset):
            def __init__(self, split):
                self.rows = split_rows(dataset, split)
                self.items, self.skipped_ids = [], []
                for r in self.rows:
                    item = training_example(tok, r, maxlen, version)
                    if item is None:
                        self.skipped_ids.append(r['id'])
                    else:
                        self.items.append(item)
                if not self.items:
                    raise ValueError(f'No usable {split} samples within {maxlen} tokens. '
                                     'Increase sequence length or review long OCR rows.')
            def __len__(self): return len(self.items)
            def __getitem__(self, i): return self.items[i]

        say('Tokenizing train and validation splits')
        training, validation = QADataset('train'), QADataset('validation')
        manifest['tokenization'] = {'train_used': len(training), 'validation_used': len(validation),
                                    'train_skipped_ids': training.skipped_ids,
                                    'validation_skipped_ids': validation.skipped_ids,
                                    'profile': tokenization_profile(tok, training.rows)}
        write_json(out / 'manifest.json', manifest)

        def collate(items):
            width = max(len(x['input_ids']) for x in items)
            batch = {}
            for field, pad in [('input_ids', tok.pad_token_id), ('attention_mask', 0), ('labels', -100)]:
                batch[field] = torch.tensor([x[field] + [pad] * (width - len(x[field])) for x in items])
            return batch

        class Log(TrainerCallback):
            def __init__(self): self.t0 = None
            def on_train_begin(self, args, state, control, **kw): self.t0 = time.perf_counter()
            def on_log(self, args, state, control, logs=None, **kwargs):
                with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(dict(logs or {}, step=state.global_step, epoch=state.epoch), allow_nan=False) + '\n')
            def on_step_end(self, args, state, control, **kw):
                done, total = state.global_step, max(state.max_steps, 1)
                elapsed = time.perf_counter() - (self.t0 or time.perf_counter())
                eta = elapsed / done * (total - done) if done else None
                write_json(out / 'progress.json', {'step': done, 'total': total, 'epoch': state.epoch,
                                                   'elapsed_seconds': elapsed, 'eta_seconds': eta, 'phase': 'training'})
                say(f'step {done}/{total} · epoch {state.epoch:.2f}' + (f' · ETA {eta/60:.1f} min' if eta else ''))

        cuda = model.device.type == 'cuda'
        every = 'steps' if config.get('checkpoint_steps') else 'epoch'
        args = TrainingArguments(output_dir=str(out / 'checkpoints'),
            num_train_epochs=config.get('epochs', 3), per_device_train_batch_size=config.get('batch_size', 1),
            per_device_eval_batch_size=1, gradient_accumulation_steps=config.get('accumulation', 8),
            learning_rate=config.get('learning_rate', 2e-4), warmup_ratio=.05, weight_decay=.01,
            # Evaluate and checkpoint every epoch, or every N steps when checkpoint_steps is set
            # (smaller N means less work lost after an interruption, at the cost of more evaluations).
            logging_steps=1, eval_strategy=every, save_strategy=every, save_total_limit=2,
            eval_steps=config.get('checkpoint_steps') or None, save_steps=config.get('checkpoint_steps') or None,
            load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            bf16=cuda and dtype == torch.bfloat16, fp16=cuda and dtype == torch.float16,
            use_cpu=not cuda, report_to='none', dataloader_num_workers=0, optim='adamw_torch',
            disable_tqdm=True, seed=config.get('seed', 42), data_seed=config.get('seed', 42),
            remove_unused_columns=False)
        trainer = Trainer(model=model, args=args, train_dataset=training, eval_dataset=validation,
                          data_collator=collate, callbacks=[Log()])
        if cuda:
            for d in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(d)
        if resume:
            say(f'Resuming from {checkpoint.name}')
            initial = {'eval_loss': manifest.get('initial_validation_loss')}
        else:
            say('Measuring validation loss before training')
            initial = trainer.evaluate()
            manifest['initial_validation_loss'] = initial['eval_loss']
            write_json(out / 'manifest.json', manifest)
        trained = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        say('Measuring validation loss of the best checkpoint')
        final = trainer.evaluate()
        if not math.isfinite(final['eval_loss']):
            raise ValueError('Non-finite validation loss')
        trainer.save_model(str(out / 'adapter')); tok.save_pretrained(out / 'adapter')
        best = trainer.state.best_model_checkpoint
        if not config.get('keep_checkpoints'):
            # Optimizer state is several times the adapter size; the best weights are already in adapter/.
            shutil.rmtree(out / 'checkpoints', ignore_errors=True)
        manifest.update(status='completed', initial_validation_loss=initial['eval_loss'],
                        final_validation_loss=final['eval_loss'], training_metrics=trained.metrics,
                        duration_seconds=manifest.get('duration_seconds', 0) + time.perf_counter() - start,
                        finished=time.time(), resumable=False,
                        peak_gpu_gib=max((torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())),
                                         default=0) / 2**30 if cuda else None,
                        best_checkpoint=Path(best).name if best else None)
        manifest['takeaways'] = training_takeaways(manifest, read_curve(run_id))
        write_json(out / 'manifest.json', manifest)
        write_json(out / 'progress.json', {'step': trainer.state.global_step, 'total': trainer.state.max_steps,
                                           'phase': 'completed'})
        return manifest
    except BaseException as exc:  # includes KeyboardInterrupt/SIGTERM-driven cancellation
        manifest.update(status='cancelled' if isinstance(exc, KeyboardInterrupt) else 'failed',
                        error=str(exc) or type(exc).__name__, finished=time.time(),
                        duration_seconds=manifest.get('duration_seconds', 0) + time.perf_counter() - start,
                        resumable=last_checkpoint(run_id) is not None)
        write_json(out / 'manifest.json', manifest)
        raise
