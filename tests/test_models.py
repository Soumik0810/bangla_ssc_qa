"""Integration tests with real Transformers/PEFT code paths.

Runs only when BNQA_TEST_MODEL_PATHS points at a model_paths.json, e.g. one produced by
`python tests/build_tiny_models.py /tmp/tiny`. Tiny random-weight stand-ins make these checks
fast on CPU; they verify plumbing and numerics, never answer quality.
"""
import os
import tempfile
import unittest
from pathlib import Path

PATHS = os.environ.get('BNQA_TEST_MODEL_PATHS')


@unittest.skipUnless(PATHS and Path(PATHS).is_file(), 'set BNQA_TEST_MODEL_PATHS to run real-model tests')
class RealModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['BNQA_MODEL_PATHS'] = PATHS
        from bnqa import config
        cls.config = config
        cls.tmp = tempfile.TemporaryDirectory()
        cls.old = config.STATE
        config.STATE = Path(cls.tmp.name)
        from bnqa.data import prepare
        from bnqa.retrieval import build_index
        cls.ds = prepare(config.ROOT / 'data' / 'sample.json')['id']
        cls.ix = build_index(cls.ds)['id']
        from bnqa.train import train
        cls.trained = train({'model': 'qwen3_06b', 'dataset': cls.ds, 'epochs': 2, 'device': 'cpu',
                         'max_length': 384, 'accumulation': 4, 'learning_rate': 5e-3}, 'run_test_qwen3')

    @classmethod
    def tearDownClass(cls):
        cls.config.STATE = cls.old
        cls.tmp.cleanup()

    def test_chat_templates_align_for_all_models(self):
        from transformers import AutoTokenizer
        from bnqa.engine import training_example
        from bnqa.data import split_rows
        row = split_rows(self.ds, 'train')[0]
        for key in self.config.MODELS:
            tok = AutoTokenizer.from_pretrained(self.config.model_source(key))
            item = training_example(tok, row, 4096)
            self.assertIsNotNone(item, key)
            labelled = [t for t in item['labels'] if t != -100]
            self.assertTrue(labelled, key)
            # The answer supervision must end on the model's turn terminator (or a newline after it).
            tail = tok.decode(labelled[-4:])
            self.assertTrue(any(m in tail for m in ['<|im_end|>', '<end_of_turn>', '<|eot_id|>', '<|end|>', '</s>']), (key, tail))

    def test_training_run_is_complete_and_lean(self):
        run = self.trained
        self.assertEqual(run['status'], 'completed')
        folder = self.config.location('runs', 'run_test_qwen3')
        self.assertTrue((folder / 'adapter' / 'adapter_config.json').exists())
        self.assertFalse((folder / 'checkpoints').exists(), 'optimizer checkpoints should be removed')
        self.assertLess(run['final_validation_loss'], run['initial_validation_loss'])
        self.assertTrue(any('Validation loss fell' in t for t in run['takeaways']))
        self.assertIn('chars_per_token', run['tokenization']['profile'])

    def test_disabled_adapter_is_exactly_the_base_model(self):
        import torch
        from peft import PeftModel
        from bnqa.engine import load_base, render_prompt
        base, tok, _ = load_base('qwen3_06b', 'none', 'cpu')
        ids = tok(render_prompt(tok, 'যদি 2x + 6 = 10 হয়, x কত?'), add_special_tokens=False, return_tensors='pt')
        with torch.inference_mode():
            ref = base(**ids).logits.clone()
        tuned = PeftModel.from_pretrained(base, self.config.location('runs', 'run_test_qwen3') / 'adapter')
        with torch.inference_mode():
            with tuned.disable_adapter():
                off = tuned(**ids).logits
            on = tuned(**ids).logits
        self.assertEqual(float((off - ref).abs().max()), 0.0)
        self.assertGreater(float((on - ref).abs().max()), 0.0, 'adapter should change the logits')

    def test_engine_reuses_one_load_across_all_four_modes(self):
        from bnqa.engine import Engine
        from bnqa.retrieval import Retriever
        eng, ret = Engine(), Retriever(self.ix, self.ds)
        q = 'Solve কর: 2x + 4 = 10. x কত?'
        common = dict(dataset=self.ds, device='cpu', max_new_tokens=8)
        outs = []
        for mode in ['raw', 'rag_raw', 'finetuned', 'rag_finetuned', 'raw']:
            src = ret.search(q, 3) if mode.startswith('rag') else None
            outs.append(eng.generate('qwen3_06b', mode, q, self.ds, 'run_test_qwen3', src, device='cpu', max_new_tokens=8))
        self.assertEqual([o['cold_load'] for o in outs], [True, False, True, False, False])
        self.assertEqual(outs[0]['answer'], outs[-1]['answer'], 'raw output must not change after attaching an adapter')
        self.assertEqual(len(outs[1]['sources']), 3)
        self.assertTrue(all(o['takeaways'] for o in outs))

    def test_compare_one_question_across_models(self):
        from bnqa.workflow import compare
        out = compare({'dataset': self.ds, 'index': self.ix, 'models': ['qwen3_06b', 'gemma3_1b'],
                       'question': 'If 2x + 5 = 13, find x.', 'device': 'cpu', 'max_new_tokens': 8})
        status = {(r['model'], r['mode']): r['status'] for r in out['results']}
        self.assertEqual(status[('qwen3_06b', 'rag_finetuned')], 'completed')
        self.assertEqual(status[('gemma3_1b', 'finetuned')], 'skipped')  # no Gemma adapter in this test
        self.assertEqual(len(out['results']), 8)
        self.assertTrue(out['takeaways'])


    def test_new_family_trains_with_fused_lora_targets(self):
        from bnqa.train import train
        run = train({'model': 'phi4_mini', 'dataset': self.ds, 'epochs': 1, 'device': 'cpu', 'max_length': 384,
                     'accumulation': 4, 'lora_targets': 'all_linear'}, 'run_test_phi')
        self.assertEqual(run['status'], 'completed')
        self.assertIn('qkv_proj', run['lora_modules'])
        self.assertEqual(run['prompt_version'], 3)

    def test_streaming_matches_answer_and_llama_date_is_fixed(self):
        from transformers import AutoTokenizer
        from bnqa.engine import Engine, render_prompt, LLAMA_DATE
        tok = AutoTokenizer.from_pretrained(self.config.model_source('llama32_3b'))
        self.assertIn(LLAMA_DATE, render_prompt(tok, 'x?'))
        chunks = []
        out = Engine().generate('qwen3_06b', 'raw', '2+2?', self.ds, max_new_tokens=10, device='cpu', on_text=chunks.append)
        self.assertEqual(''.join(chunks).strip(), out['answer'])

    def test_cancel_then_resume_training(self):
        import json, subprocess, sys, time
        from bnqa.train import train, read_curve
        cfg = {'model': 'qwen3_06b', 'dataset': self.ds, 'epochs': 8, 'device': 'cpu', 'max_length': 384,
               'accumulation': 1, 'checkpoint_steps': 5, 'learning_rate': 1e-3}
        job = 'job_cancel_resume'
        folder = self.config.location('jobs', job)
        self.config.write_json(folder / 'request.json', {'action': 'train', 'config': cfg})
        env = dict(os.environ, BNQA_HOME=str(self.config.STATE), BNQA_JOB_ID=job)
        proc = subprocess.Popen([sys.executable, '-m', 'bnqa.cli', 'worker', job], cwd=self.config.ROOT, env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 240
        run_id = None
        while time.time() < deadline and proc.poll() is None:
            runs = [m for m in self.config.catalog('runs') if m.get('job') == job]
            if runs and list((self.config.location('runs', runs[0]['id']) / 'checkpoints').glob('checkpoint-*/trainer_state.json')):
                run_id = runs[0]['id']; break
            time.sleep(.1)
        try:
            self.assertIsNotNone(run_id, 'no checkpoint before timeout')
            (folder / 'cancel').touch()  # the same mechanism the server uses on every OS
            self.assertEqual(proc.wait(120), 130)
        finally:
            if proc.poll() is None:
                proc.kill()
        m = self.config.read_json(self.config.location('runs', run_id) / 'manifest.json')
        self.assertEqual(m['status'], 'cancelled'); self.assertTrue(m['resumable'])
        self.assertEqual(json.loads((folder / 'result.json').read_text())['status'], 'cancelled')
        done = train(m['config'], run_id, resume=True)
        self.assertEqual(done['status'], 'completed'); self.assertGreaterEqual(done['resumed_from_step'], 5)
        steps = [r['step'] for r in read_curve(run_id) if 'loss' in r]
        self.assertEqual(steps, sorted(set(steps)), 'no duplicated steps after resume')

if __name__ == '__main__':
    unittest.main()
