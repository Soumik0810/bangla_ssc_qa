"""Build tiny, randomly initialised stand-ins for the eight checkpoints.

PURPOSE: exercise the real training/inference code paths (Transformers model classes, chat
templates, tokenizers, LoRA, adapter save/reload, generation) on a machine that cannot download
or run the real 0.6B-4B checkpoints. Outputs are gibberish by construction. Results produced
with these folders measure PLUMBING ONLY, never answer quality.

Inputs (downloaded from the llama.cpp GitHub repository by `fetch`):
  - ggml-vocab-qwen2.gguf       real Qwen2/Qwen2.5/Qwen3 byte-level BPE vocabulary
  - ggml-vocab-llama-spm.gguf   SentencePiece vocabulary used for the Gemma and Mistral stand-ins
  - ggml-vocab-llama-bpe.gguf   real Llama 3 byte-level BPE vocabulary
  - ggml-vocab-phi-3.gguf       real Phi-3 vocabulary (Phi-4-mini stand-in)
  - chat templates: Qwen3, Qwen2.5, Llama 3.2 (official), Phi-3.5 and Mistral [INST] format

Usage:
  python tests/build_tiny_models.py OUT_DIR [--vocab-dir DIR]
Then point the app at them:
  BNQA_MODEL_PATHS=OUT_DIR/model_paths.json python -m bnqa.cli serve
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

LLAMA_CPP = 'https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/'
FILES = ['ggml-vocab-qwen2.gguf', 'ggml-vocab-llama-spm.gguf', 'ggml-vocab-llama-bpe.gguf', 'ggml-vocab-phi-3.gguf',
         'templates/Qwen-Qwen3-0.6B.jinja', 'templates/Qwen-Qwen2.5-7B-Instruct.jinja',
         'templates/meta-llama-Llama-3.2-3B-Instruct.jinja', 'templates/microsoft-Phi-3.5-mini-instruct.jinja',
         'templates/mistralai-Mistral-Nemo-Instruct-2407.jinja']

# Gemma 3 text path: system text merged into the first user turn, content trimmed.
GEMMA3_TEMPLATE = (
    "{{ bos_token }}{%- if messages[0]['role'] == 'system' -%}"
    "{%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}{%- set loop_messages = messages[1:] -%}"
    "{%- else -%}{%- set first_user_prefix = '' -%}{%- set loop_messages = messages -%}{%- endif -%}"
    "{%- for message in loop_messages -%}"
    "{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{%- endif -%}"
    "{%- if message['role'] == 'assistant' -%}{%- set role = 'model' -%}{%- else -%}{%- set role = message['role'] -%}{%- endif -%}"
    "{{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else '') }}"
    "{{ message['content'] | trim }}{{ '<end_of_turn>\n' }}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<start_of_turn>model\n' }}{%- endif -%}")

SPECS = {
    # key: (architecture, vocab file, template, hidden, layers)
    'qwen3_06b': ('qwen3', 'ggml-vocab-qwen2.gguf', 'Qwen-Qwen3-0.6B.jinja', 64, 2),
    'gemma3_1b': ('gemma3', 'ggml-vocab-llama-spm.gguf', None, 64, 2),
    'qwen25_15b': ('qwen2', 'ggml-vocab-qwen2.gguf', 'Qwen-Qwen2.5-7B-Instruct.jinja', 64, 2),
    'qwen3_17b': ('qwen3', 'ggml-vocab-qwen2.gguf', 'Qwen-Qwen3-0.6B.jinja', 96, 2),
    'qwen3_4b': ('qwen3', 'ggml-vocab-qwen2.gguf', 'Qwen-Qwen3-0.6B.jinja', 128, 3),
    'llama32_3b': ('llama', 'ggml-vocab-llama-bpe.gguf', 'meta-llama-Llama-3.2-3B-Instruct.jinja', 64, 2),
    'phi4_mini': ('phi3', 'ggml-vocab-phi-3.gguf', 'microsoft-Phi-3.5-mini-instruct.jinja', 64, 2),
    'mistral_7b': ('mistral', 'ggml-vocab-llama-spm.gguf', 'mistralai-Mistral-Nemo-Instruct-2407.jinja', 64, 2),
}


def fetch(vocab_dir):
    vocab_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = vocab_dir / Path(name).name
        if not target.exists():
            print('download', name, flush=True)
            urllib.request.urlretrieve(LLAMA_CPP + name, target)


def tokenizer_for(arch, vocab_dir, vocab, template):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(vocab_dir), gguf_file=vocab)
    if arch in {'qwen3', 'qwen2'}:
        extra = ['<|im_start|>', '<|im_end|>'] + (['<think>', '</think>'] if arch == 'qwen3' else [])
        tok.add_special_tokens({'additional_special_tokens': extra})
        if arch == 'qwen3':
            # Qwen3 marks think tags as added but NOT special, so they survive skip_special_tokens.
            tok.add_tokens(['<think>', '</think>'], special_tokens=False)
        tok.eos_token, tok.pad_token = '<|im_end|>', '<|endoftext|>'
        tok.chat_template = (vocab_dir / template).read_text(encoding='utf-8')
    elif arch == 'llama':
        tok.bos_token, tok.eos_token = '<|begin_of_text|>', '<|eot_id|>'
        tok.pad_token = None  # like the real checkpoint: the engine falls back to eos
        tok.chat_template = (vocab_dir / template).read_text(encoding='utf-8')
    elif arch == 'phi3':
        tok.add_special_tokens({'additional_special_tokens': ['<|user|>', '<|assistant|>', '<|end|>', '<|system|>']})
        tok.eos_token, tok.pad_token = '<|end|>', '<|endoftext|>'
        tok.chat_template = (vocab_dir / template).read_text(encoding='utf-8')
    elif arch == 'mistral':
        tok.bos_token, tok.eos_token, tok.pad_token = '<s>', '</s>', None
        tok.chat_template = (vocab_dir / template).read_text(encoding='utf-8')
    else:
        tok.add_special_tokens({'additional_special_tokens': ['<start_of_turn>', '<end_of_turn>']})
        tok.bos_token, tok.eos_token = '<s>', '<end_of_turn>'
        tok.pad_token = '<unk>'
        tok.chat_template = GEMMA3_TEMPLATE
    return tok


def build(out, vocab_dir, only=None):
    import torch
    from transformers import (GenerationConfig, Gemma3ForCausalLM, Gemma3TextConfig, LlamaConfig, LlamaForCausalLM,
                              MistralConfig, MistralForCausalLM, Phi3Config, Phi3ForCausalLM,
                              Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM)
    fetch(vocab_dir)
    index = out / 'model_paths.json'
    paths = json.loads(index.read_text(encoding='utf-8')) if only and index.exists() else {}
    for key, (arch, vocab, template, hidden, layers) in SPECS.items():
        if only and key not in only:
            continue
        torch.manual_seed(0)
        tok = tokenizer_for(arch, vocab_dir, vocab, template)
        common = dict(vocab_size=len(tok), hidden_size=hidden, intermediate_size=hidden * 2,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=8192, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                      eos_token_id=tok.eos_token_id, tie_word_embeddings=True)
        if arch == 'qwen3':
            model = Qwen3ForCausalLM(Qwen3Config(head_dim=hidden // 4, **common))
        elif arch == 'qwen2':
            model = Qwen2ForCausalLM(Qwen2Config(**common))
        elif arch == 'llama':
            model = LlamaForCausalLM(LlamaConfig(bos_token_id=tok.bos_token_id, **common))
        elif arch == 'phi3':
            model = Phi3ForCausalLM(Phi3Config(bos_token_id=tok.bos_token_id, **common))
        elif arch == 'mistral':
            model = MistralForCausalLM(MistralConfig(bos_token_id=tok.bos_token_id, sliding_window=None, **common))
        else:
            model = Gemma3ForCausalLM(Gemma3TextConfig(head_dim=hidden // 4, sliding_window=512,
                                                       bos_token_id=tok.bos_token_id, **common))
        model.generation_config = GenerationConfig(eos_token_id=tok.eos_token_id, pad_token_id=common['pad_token_id'],
                                                   bos_token_id=tok.bos_token_id)
        folder = out / key
        model.save_pretrained(folder)
        tok.save_pretrained(folder)
        (folder / 'STAND_IN_README.txt').write_text(
            f'Random-weight {arch} stand-in for {key}. Plumbing tests only; outputs are meaningless.\n',
            encoding='utf-8')
        paths[key] = str(folder.resolve())
        print(key, arch, f'{sum(p.numel() for p in model.parameters())/1e6:.1f}M params', flush=True)
    index.write_text(json.dumps({k: paths[k] for k in SPECS if k in paths}, indent=2), encoding='utf-8')
    return paths


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--vocab-dir', default=None)
    p.add_argument('--only', nargs='*', help='rebuild only these keys and keep the others in model_paths.json')
    a = p.parse_args()
    out = Path(a.out).resolve()
    build(out, Path(a.vocab_dir).resolve() if a.vocab_dir else out / '_vocab', a.only)
    sys.exit(0)
