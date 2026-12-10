"""Adds Llama-3.1-Nemotron-Nano-4B-v1.1 to Bangla-English QA Lab.

Usage:  python add_nemotron.py C:\\Users\\User\\bangla_qa_lab
Changes two files (backups are saved as *.bak):
  bnqa/config.py  - a new model entry 'nemotron_nano_4b'
  bnqa/engine.py  - models can carry a system prompt; Nemotron gets 'detailed thinking off'
Safe to run twice: it stops if the change is already there.
"""
import sys, shutil
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
cfg, eng = root / 'bnqa' / 'config.py', root / 'bnqa' / 'engine.py'
for p in (cfg, eng):
    if not p.is_file():
        sys.exit(f'Cannot find {p}. Give the app folder as the argument.')

C_ANCHOR = "    'phi4_mini':"
C_NEW = ("    'nemotron_nano_4b': {'repo': 'nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1', 'size': '4B', 'params_b': 4.5, "
         "'family': 'llama', 'license': 'NVIDIA Open Model License; Llama 3.1 Community License', 'attn': 'sdpa', "
         "'lora': 'standard', 'system': 'detailed thinking off'},\n")

E_OLD1 = "def _template(tokenizer, messages, generation):\n"
E_NEW1 = ("def _template(tokenizer, messages, generation):\n"
          "    # A model entry may carry a system prompt (Nemotron: 'detailed thinking off' switches reasoning off).\n"
          "    system = getattr(tokenizer, 'bnqa_system', None)\n"
          "    if system:\n"
          "        messages = [{'role': 'system', 'content': system}] + messages\n")
E_OLD2 = "    if tokenizer.pad_token_id is None:\n        tokenizer.pad_token = tokenizer.eos_token\n"
E_NEW2 = E_OLD2 + "    tokenizer.bnqa_system = MODELS[model_key].get('system')\n"

c, e = cfg.read_text(encoding='utf-8'), eng.read_text(encoding='utf-8')
if 'nemotron_nano_4b' in c or 'bnqa_system' in e:
    sys.exit('Already patched. Nothing changed.')
errors = []
if c.count(C_ANCHOR) != 1: errors.append('config.py: the line "phi4_mini" was not found exactly once')
if e.count(E_OLD1) != 1: errors.append('engine.py: _template() header not found exactly once')
if e.count(E_OLD2) != 1: errors.append('engine.py: pad_token lines not found exactly once')
if errors:
    sys.exit('NOT patched (your files differ from what I expected):\n  ' + '\n  '.join(errors))

shutil.copy(cfg, str(cfg) + '.bak'); shutil.copy(eng, str(eng) + '.bak')
cfg.write_text(c.replace(C_ANCHOR, C_NEW + C_ANCHOR, 1), encoding='utf-8')
eng.write_text(e.replace(E_OLD1, E_NEW1, 1).replace(E_OLD2, E_NEW2, 1), encoding='utf-8')
print('Patched. Backups: config.py.bak, engine.py.bak. Restart the app.')
