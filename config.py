import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get('BNQA_HOME', ROOT / 'workspace')).expanduser().resolve()
MODELS = {
    'qwen3_06b': {'repo': 'Qwen/Qwen3-0.6B', 'size': '0.6B', 'params_b': 0.6, 'family': 'qwen3', 'license': 'Apache-2.0', 'attn': 'sdpa', 'lora': 'standard'},
    'gemma3_1b': {'repo': 'google/gemma-3-1b-it', 'size': '1B', 'params_b': 1.0, 'family': 'gemma3', 'license': 'Gemma; gated download', 'attn': 'eager', 'lora': 'standard', 'gated': True},
    'qwen25_15b': {'repo': 'Qwen/Qwen2.5-1.5B-Instruct', 'size': '1.5B', 'params_b': 1.5, 'family': 'qwen2', 'license': 'Apache-2.0', 'attn': 'sdpa', 'lora': 'standard'},
    'qwen3_17b': {'repo': 'Qwen/Qwen3-1.7B', 'size': '1.7B', 'params_b': 1.7, 'family': 'qwen3', 'license': 'Apache-2.0', 'attn': 'sdpa', 'lora': 'standard'},
    'llama32_3b': {'repo': 'meta-llama/Llama-3.2-3B-Instruct', 'size': '3.2B', 'params_b': 3.2, 'family': 'llama', 'license': 'Llama 3.2 Community License; gated download', 'attn': 'sdpa', 'lora': 'standard', 'gated': True},
    'nemotron_nano_4b': {'repo': 'nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1', 'size': '4B', 'params_b': 4.5, 'family': 'llama', 'license': 'NVIDIA Open Model License; Llama 3.1 Community License', 'attn': 'sdpa', 'lora': 'standard', 'system': 'detailed thinking off'},
    'phi4_mini': {'repo': 'microsoft/Phi-4-mini-instruct', 'size': '3.8B', 'params_b': 3.8, 'family': 'phi3', 'license': 'MIT', 'attn': 'sdpa', 'lora': 'phi3'},
    'qwen3_4b': {'repo': 'Qwen/Qwen3-4B', 'size': '4B', 'params_b': 4.0, 'family': 'qwen3', 'license': 'Apache-2.0', 'attn': 'sdpa', 'lora': 'standard'},
    'mistral_7b': {'repo': 'mistralai/Mistral-7B-Instruct-v0.3', 'size': '7.2B', 'params_b': 7.2, 'family': 'mistral', 'license': 'Apache-2.0', 'attn': 'sdpa', 'lora': 'standard'},
}
# Approximate memory needed to load weights for inference (GiB): 16-bit ~2.2 bytes/param, 4-bit ~0.75.
for _m in MODELS.values():
    _m['vram_16bit_gb'] = round(_m['params_b'] * 2.2 + 0.8, 1)
    _m['vram_4bit_gb'] = round(_m['params_b'] * 0.75 + 0.8, 1)
MODES = ['raw', 'finetuned', 'rag_raw', 'rag_finetuned']
MODE_LABELS = {'raw': 'Raw', 'finetuned': 'Fine-tuned', 'rag_raw': 'RAG + raw', 'rag_finetuned': 'RAG + fine-tuned'}

def model_paths():
    """Optional local weight folders, e.g. for offline machines or pre-downloaded checkpoints.

    Sources, later wins: <workspace>/model_paths.json, then BNQA_MODEL_PATHS (a JSON file path
    or an inline JSON object). Keys are model keys from MODELS, values are local folders."""
    merged = {}
    candidates = [STATE / 'model_paths.json']
    env = os.environ.get('BNQA_MODEL_PATHS', '').strip()
    for source in candidates + ([env] if env else []):
        try:
            if isinstance(source, Path) or not source.startswith('{'):
                path = Path(source)
                if not path.is_file():
                    continue
                obj = json.loads(path.read_text(encoding='utf-8'))
            else:
                obj = json.loads(source)
        except (OSError, ValueError) as exc:
            raise ValueError(f'Invalid model path override {source}: {exc}')
        for key, folder in obj.items():
            if key not in MODELS:
                raise ValueError(f'Unknown model key in model path override: {key}')
            merged[key] = str(Path(folder).expanduser())
    return merged

def model_source(key):
    """Local folder override if configured, otherwise the Hugging Face repository id."""
    if key not in MODELS:
        raise ValueError('Unknown model')
    return model_paths().get(key, MODELS[key]['repo'])

def gpu_slots():
    """GPU ids the scheduler may use. BNQA_GPUS='0,1' overrides detection; 'none' forces CPU."""
    env = os.environ.get('BNQA_GPUS', '').strip()
    if env:
        return [] if env.lower() in {'none', 'cpu'} else [g.strip() for g in env.split(',') if g.strip().isdigit()]
    import shutil, subprocess
    if not shutil.which('nvidia-smi'):
        return []
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10).stdout
        return [x.strip() for x in out.splitlines() if x.strip().isdigit()]
    except (OSError, subprocess.SubprocessError):
        return []

def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', value):
        raise ValueError('Invalid identifier')
    return value

def location(kind, ident):
    if kind not in {'datasets', 'runs', 'indexes', 'jobs', 'reports'}:
        raise ValueError('Invalid storage category')
    return STATE / kind / safe_id(ident)

def _retry(fn, tries=40, delay=.05):
    """Windows briefly locks a file while another process (worker, antivirus, indexer) has it open.
    A PermissionError there is transient, so retry for about two seconds before giving up."""
    for i in range(tries):
        try:
            return fn()
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(delay)


def read_json(path):
    return _retry(lambda: json.loads(Path(path).read_text(encoding='utf-8')))

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    _retry(lambda: tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8'))
    _retry(lambda: tmp.replace(path))

def catalog(kind):
    folder = STATE / kind
    return [read_json(p) for p in sorted(folder.glob('*/manifest.json'))]
