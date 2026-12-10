import _thread
import argparse
import json
import signal
import sys
import threading
import time
import traceback
from .config import location, write_json, read_json

TERMINATING = False  # set when the process itself is asked to stop (not just the current job)


def _cancel_on_sigterm():
    """SIGTERM (Linux/macOS) or Ctrl+Break (Windows) -> KeyboardInterrupt, so cleanup code runs."""
    def handler(signum, frame):
        global TERMINATING
        TERMINATING = True
        raise KeyboardInterrupt('terminated')
    signal.signal(signal.SIGTERM, handler)
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, handler)


class CancelWatch:
    """Watches jobs/<id>/cancel. When the server creates that file, generation is stopped through
    `stop` (checked between tokens) and the main thread receives KeyboardInterrupt, so `finally`
    blocks, run manifests and checkpoints are handled by normal Python cleanup on every OS."""

    def __init__(self, folder):
        self.flag, self.stop, self.done = folder / 'cancel', threading.Event(), threading.Event()
        # interrupt_main() does nothing when SIGINT is ignored, which is the case for processes started
        # in the background (nohup, '&', some service managers). Restore Python's handler first.
        if threading.current_thread() is threading.main_thread() and \
                signal.getsignal(signal.SIGINT) in (signal.SIG_IGN, signal.SIG_DFL, None):
            signal.signal(signal.SIGINT, signal.default_int_handler)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.done.wait(.25):
            if self.flag.exists():
                self.stop.set()
                if not self.done.is_set():
                    _thread.interrupt_main()
                return

    def close(self):
        self.done.set()


class Stream:
    """Appends live answer text to jobs/<id>/stream.jsonl; the server relays it to the browser."""

    def __init__(self, folder):
        self.f = (folder / 'stream.jsonl').open('a', encoding='utf-8')

    def __call__(self, event):
        self.f.write(json.dumps(event, ensure_ascii=False) + '\n'); self.f.flush()

    def close(self):
        self.f.close()


def _run_job(ident, engine=None, log=None):
    from .workflow import execute
    folder = location('jobs', ident)
    request = read_json(folder / 'request.json')
    say = (lambda s: print(s, file=log, flush=True)) if log else (lambda s: print(s, flush=True))
    watch, stream = CancelWatch(folder), Stream(folder)
    try:
        result = execute(request['action'], request['config'], say, request.get('demo', False), engine,
                         stream=stream, stop_event=watch.stop)
        watch.close()
        write_json(folder / 'result.json', result)
        return 0
    except KeyboardInterrupt:
        watch.close()
        write_json(folder / 'result.json', {'error': 'Cancelled by user', 'status': 'cancelled'})
        say('Cancelled')
        raise
    except Exception as exc:
        watch.close()
        write_json(folder / 'result.json', {'error': str(exc), 'type': type(exc).__name__})
        say(traceback.format_exc())
        return 1
    finally:
        stream({'end': True}); stream.close()


def chat_worker():
    """Persistent inference process. Protocol: the server writes one job id per line to stdin;
    the worker replies '<job id> <exit code>' on stdout. The model stays loaded between jobs,
    and a cancelled question does not end the worker."""
    from .engine import Engine
    engine = Engine()
    for line in sys.stdin:
        ident = line.strip()
        if not ident:
            continue
        code = 1
        try:
            with (location('jobs', ident) / 'output.log').open('a', encoding='utf-8') as log:
                print(f'Warm worker: {"model in memory " + str(engine.key) if engine.key else "no model loaded yet"}',
                      file=log, flush=True)
                started = time.perf_counter()
                code = _run_job(ident, engine, log)
                print(f'Finished in {time.perf_counter() - started:.1f} s', file=log, flush=True)
        except KeyboardInterrupt:
            if TERMINATING:
                break
            code = 130  # this question was cancelled; keep serving
        except Exception as exc:  # never let one job kill the worker silently
            print(f'Worker error: {exc}', file=sys.stderr, flush=True)
        try:
            print(ident, code, flush=True)
        except KeyboardInterrupt:  # a late cancel signal for a job that had already finished
            if TERMINATING:
                break
            print(ident, code, flush=True)


def main():
    p = argparse.ArgumentParser(prog='bnqa', description='Bangla-English QA Lab')
    sub = p.add_subparsers(dest='command', required=True)
    serve = sub.add_parser('serve'); serve.add_argument('--port', type=int, default=8765); serve.add_argument('--demo', action='store_true')
    prep = sub.add_parser('prepare', help='Import a dataset; columns are aligned to sample.json automatically')
    prep.add_argument('file'); prep.add_argument('--question'); prep.add_argument('--answer'); prep.add_argument('--group')
    prep.add_argument('--final'); prep.add_argument('--sheet'); prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--latex', choices=['keep', 'plain'], default='keep',
                      help='plain converts LaTeX such as $\\frac{1}{2}$ to Unicode text')
    insp = sub.add_parser('inspect', help='Show the detected column mapping without importing')
    insp.add_argument('file'); insp.add_argument('--sheet')
    work = sub.add_parser('worker'); work.add_argument('job')
    sub.add_parser('chat-worker')
    for name in ['index', 'train', 'train_all', 'chat', 'compare', 'benchmark', 'resume_train', 'resume_benchmark', 'combine']:
        cmd = sub.add_parser(name); cmd.add_argument('--config', required=True, help='JSON configuration file')
    sub.add_parser('doctor')
    args = p.parse_args()
    if args.command == 'serve':
        from .server import serve
        serve(args.port, args.demo); return
    if args.command == 'chat-worker':
        _cancel_on_sigterm()
        try: chat_worker()
        except KeyboardInterrupt: pass
        return
    if args.command == 'worker':
        _cancel_on_sigterm()
        try: sys.exit(_run_job(args.job))
        except KeyboardInterrupt: sys.exit(130)
    if args.command == 'prepare':
        from .data import prepare
        mapping = {'final_answer': args.final} if args.final else None
        result = prepare(args.file, args.question, args.answer, args.group, args.sheet, args.seed, mapping, args.latex)
    elif args.command == 'inspect':
        from .data import inspect
        result = inspect(args.file, args.sheet)
    elif args.command == 'doctor':
        import importlib.util, platform
        from .config import STATE, model_paths, gpu_slots
        import os
        result = {'python': sys.version, 'python_executable': sys.executable, 'platform': platform.platform(),
                  'conda_env': os.environ.get('CONDA_DEFAULT_ENV') or (sys.prefix if os.path.isdir(os.path.join(sys.prefix, 'conda-meta')) else None),
                  'workspace': str(STATE),
                  'model_path_overrides': model_paths(),
                  'scheduler_gpu_slots': gpu_slots(),
                  'huggingface_token': bool(os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')),
                  'packages': {x: bool(importlib.util.find_spec(x)) for x in ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'openpyxl', 'sentence_transformers', 'numpy']}}
        if result['packages']['torch']:
            import torch
            result['torch'] = torch.__version__
            result['cuda_available'] = torch.cuda.is_available()
            result['gpus'] = [f'{torch.cuda.get_device_name(i)} · {torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GiB'
                              for i in range(torch.cuda.device_count())]
    else:
        from .workflow import execute
        # Progress goes to stderr so stdout stays machine-readable JSON.
        result = execute(args.command, read_json(args.config), lambda x: print(x, file=sys.stderr, flush=True))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
