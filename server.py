"""Loopback-only research server with a job queue, GPU-slot scheduling and live answer streaming.

Jobs wait in a queue and start when a slot is free. Each GPU is one slot (BNQA_GPUS overrides
detection); without GPUs there is one CPU slot. Training and benchmarks run in their own worker
processes, pinned to their GPU(s) with CUDA_VISIBLE_DEVICES, so several run in parallel on a
multi-GPU machine. Questions go to a warm worker that keeps the model loaded.
"""
import base64
import json
import mimetypes
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from . import config
from .config import (ROOT, MODELS, MODES, MODE_LABELS, catalog, location, read_json, write_json,
                     model_paths, gpu_slots, safe_id)
from .data import prepare, inspect
from .train import read_curve, last_checkpoint
from .workflow import validate, new_id, combine_reports, train_all_summary

HEAVY = {'train', 'benchmark', 'resume_train', 'resume_benchmark'}  # one worker process + GPU slot(s)
LIGHT = {'index'}                                                    # worker process, no GPU slot
INTERACTIVE = {'chat', 'compare'}                                    # warm worker
GROUP = {'train_all'}                                                # expands into one train job per model
ACTIONS = HEAVY | LIGHT | INTERACTIVE | GROUP
STATIC = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/render.js': 'render.js',
          '/vendor/katex/katex.min.js': 'vendor/katex/katex.min.js'}
CSP = "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
# The exported report renders formulas with inline scripts; it may run them but may not connect anywhere.
REPORT_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'"
WINDOWS = os.name == 'nt'


def _child_env(job=None, gpus=None):
    env = dict(os.environ, BNQA_HOME=str(config.STATE), PYTHONUNBUFFERED='1')
    if job:
        env['BNQA_JOB_ID'] = job
    if gpus is not None:
        env['CUDA_VISIBLE_DEVICES'] = ','.join(gpus)
    return env


def _popen(args, **kw):
    if WINDOWS:  # own process group, so Ctrl+Break can reach the worker without touching the server
        kw['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(args, **kw)


def sweep_interrupted(job=None):
    """Mark records left 'running' or 'queued' as interrupted: all of them at start-up, or only those
    created by `job` when that job ended abnormally (other jobs may still be running)."""
    for kind in ['jobs', 'runs', 'reports']:
        for m in catalog(kind):
            if m.get('status') not in ('running', 'queued'):
                continue
            if job is not None and m.get('job') != job and m.get('id') != job:
                continue
            m['status'] = 'interrupted'
            if kind == 'runs':
                m['resumable'] = last_checkpoint(m['id']) is not None
            if kind == 'reports':
                m['resumable'] = (location('reports', m['id']) / 'partial').exists()
            write_json(location(kind, m['id']) / 'manifest.json', m)


class ChatWorker:
    """Persistent `bnqa.cli chat-worker` process; one question at a time."""

    def __init__(self):
        self.proc, self.lock = None, threading.Lock()

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def ensure(self, gpus):
        if not self.alive():
            log = (config.STATE / 'chat_worker.log').open('ab')
            self.proc = _popen([sys.executable, '-u', '-m', 'bnqa.cli', 'chat-worker'], cwd=ROOT, env=_child_env(gpus=gpus),
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding='utf-8', bufsize=1)

    def run(self, ident):
        with self.lock:
            try:
                self.proc.stdin.write(ident + '\n'); self.proc.stdin.flush()
                reply = self.proc.stdout.readline()
            except (BrokenPipeError, OSError, AttributeError, ValueError):
                return None
            if not reply:
                return None
            got, _, code = reply.strip().partition(' ')
            return int(code) if got == ident and code.lstrip('-').isdigit() else 1

    def stop(self):
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()


class Scheduler:
    def __init__(self, demo=False):
        gpus = [] if demo else gpu_slots()
        self.gpu_mode = bool(gpus)
        self.slots = gpus or ['cpu']
        self.busy = {}                 # slot -> job id, 'chat' or 'stopping'
        self.queue, self.jobs, self.procs = [], {}, {}
        self.cancelled, self.demo = set(), demo
        self.chat, self.chat_slot, self.chat_job = ChatWorker(), None, None
        self.lock, self.wake = threading.RLock(), threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    # ---------------------------------------------------------------- submission
    def submit(self, action, config, parent=None):
        if action not in ACTIONS:
            raise ValueError('Unknown action')
        validate(config)
        ident = new_id('job')
        folder = location('jobs', ident)
        write_json(folder / 'request.json', {'action': action, 'config': config, 'demo': self.demo})
        need = 0 if action in LIGHT else min(config.get('gpus', 1), len(self.slots)) if self.gpu_mode else 1
        summary = config.get('model') if action in {'train', 'chat'} else config.get('run') or config.get('report') or action
        manifest = {'id': ident, 'action': action, 'status': 'queued', 'created': time.time(), 'summary': summary,
                    'slots_requested': need, 'parent': parent}
        write_json(folder / 'manifest.json', manifest)
        with self.lock:
            self.jobs[ident] = {'action': action, 'config': config, 'need': need, 'slots': [], 'manifest': manifest}
            if action in GROUP:
                manifest.update(status='running', started=time.time())
                write_json(folder / 'manifest.json', manifest)
                threading.Thread(target=self._group, args=(ident, config), daemon=True).start()
            else:
                self.queue.append(ident)
        self.wake.set()
        return manifest

    # ---------------------------------------------------------------- dispatch loop
    def _loop(self):
        while True:
            self.wake.wait(.5); self.wake.clear()
            try:
                with self.lock:
                    self._dispatch()
            except Exception as exc:  # the loop must survive anything
                print('Scheduler error:', exc, file=sys.stderr)

    def _free(self):
        if self.chat_slot and not self.chat.alive() and self.busy.get(self.chat_slot) == 'chat':
            del self.busy[self.chat_slot]; self.chat_slot = None  # warm worker died
        return [s for s in self.slots if s not in self.busy]

    def _dispatch(self):
        free = self._free()
        heavy_waiting = False
        for ident in list(self.queue):
            job = self.jobs[ident]
            action = job['action']
            if action in LIGHT:
                self.queue.remove(ident); self._start_process(ident, [])
            elif action in INTERACTIVE:
                if self.chat_job:
                    continue
                if not (self.chat.alive() and self.chat_slot):
                    if not free or heavy_waiting:
                        continue
                    self.chat_slot = free.pop(0); self.busy[self.chat_slot] = 'chat'
                    self.chat.ensure([] if self.chat_slot == 'cpu' else [self.chat_slot])
                self.queue.remove(ident); self._start_interactive(ident)
            else:
                if heavy_waiting:
                    continue  # heavy jobs start in submission order
                if len(free) < job['need'] and self.chat_slot and not self.chat_job and self.busy.get(self.chat_slot) == 'chat':
                    slot = self.chat_slot  # free the warm worker's slot for queued heavy work
                    self.busy[slot] = 'stopping'; self.chat_slot = None
                    threading.Thread(target=self._stop_chat, args=(slot,), daemon=True).start()
                if len(free) >= job['need']:
                    slots = [free.pop(0) for _ in range(job['need'])]
                    self.queue.remove(ident); self._start_process(ident, slots)
                else:
                    heavy_waiting = True
        for pos, ident in enumerate(self.queue):
            m = self.jobs[ident]['manifest']
            if m.get('queue_position') != pos + 1:
                m['queue_position'] = pos + 1
                write_json(location('jobs', ident) / 'manifest.json', m)

    def _stop_chat(self, slot):
        self.chat.stop()
        with self.lock:
            self.busy.pop(slot, None)
        self.wake.set()

    def _mark_running(self, ident, slots):
        job = self.jobs[ident]
        job['slots'] = slots
        for s in slots:
            self.busy[s] = ident
        m = job['manifest']
        m.update(status='running', started=time.time(), slots=[s for s in slots], queue_position=None)
        write_json(location('jobs', ident) / 'manifest.json', m)
        return m

    def _start_process(self, ident, slots):
        self._mark_running(ident, slots)
        folder = location('jobs', ident)
        log = (folder / 'output.log').open('ab')
        gpus = slots if self.gpu_mode and slots else None
        proc = _popen([sys.executable, '-u', '-m', 'bnqa.cli', 'worker', ident], cwd=ROOT,
                      stdout=log, stderr=subprocess.STDOUT, env=_child_env(ident, gpus))
        self.procs[ident] = proc
        threading.Thread(target=self._wait, args=(ident, proc, log), daemon=True).start()

    def _start_interactive(self, ident):
        self._mark_running(ident, [])
        self.chat_job = ident
        threading.Thread(target=self._interactive, args=(ident,), daemon=True).start()

    def _wait(self, ident, proc, log):
        code = proc.wait(); log.close()
        self._finish(ident, code)

    def _interactive(self, ident):
        code = self.chat.run(ident)
        folder = location('jobs', ident)
        if code is None:
            if not (folder / 'result.json').exists():
                write_json(folder / 'result.json', {'error': 'The inference worker stopped (cancelled, out of memory, '
                                                             'or failed to start). See chat_worker.log in the workspace.'})
            code = 1
        self._finish(ident, code)

    def _finish(self, ident, code):
        with self.lock:
            job = self.jobs.get(ident, {})
            for s in job.get('slots', []):
                self.busy.pop(s, None)
            if self.chat_job == ident:
                self.chat_job = None
            self.procs.pop(ident, None)
            m = job.get('manifest') or read_json(location('jobs', ident) / 'manifest.json')
            status = 'cancelled' if ident in self.cancelled else 'completed' if code == 0 else 'failed'
            m.update(status=status, exit_code=code, finished=time.time())
            write_json(location('jobs', ident) / 'manifest.json', m)
        if status != 'completed':
            sweep_interrupted(ident)
        self.wake.set()

    # ---------------------------------------------------------------- groups, cancel
    def _group(self, ident, config):
        """train_all: one queued train job per model; with several GPUs they run in parallel."""
        folder = location('jobs', ident)
        models = config.get('models') or list(MODELS)
        children = [self.submit('train', dict(config, model=m), parent=ident)['id'] for m in models]
        with self.lock:
            self.jobs[ident]['children'] = children
            self.jobs[ident]['manifest']['children'] = children
            write_json(folder / 'manifest.json', self.jobs[ident]['manifest'])
        with (folder / 'output.log').open('a', encoding='utf-8') as log:
            print(f'Queued {len(children)} training jobs: ' + ', '.join(models), file=log, flush=True)
            done = set()
            while len(done) < len(children):
                time.sleep(1)
                for child, model in zip(children, models):
                    if child in done:
                        continue
                    status = read_json(location('jobs', child) / 'manifest.json').get('status')
                    if status not in ('queued', 'running'):
                        done.add(child); print(f'{model}: {status}', file=log, flush=True)
        results = []
        for child, model in zip(children, models):
            cf = location('jobs', child)
            res = read_json(cf / 'result.json') if (cf / 'result.json').exists() else {}
            status = read_json(cf / 'manifest.json').get('status')
            results.append({'model': model, 'job': child, 'run': res.get('id'),
                            'status': res.get('status') or ('cancelled' if status == 'cancelled' else 'failed'),
                            'error': res.get('error'), 'initial_validation_loss': res.get('initial_validation_loss'),
                            'final_validation_loss': res.get('final_validation_loss')})
        write_json(folder / 'result.json', {'models': results, 'takeaways': train_all_summary(results)})
        self._finish(ident, 0 if all(r['status'] == 'completed' for r in results) else 1)

    def cancel(self, ident):
        with self.lock:
            job = self.jobs.get(ident)
            if not job:
                raise ValueError('Job is not active')
            m = job['manifest']
            if ident in self.queue:  # not started yet: just drop it
                self.queue.remove(ident)
                m.update(status='cancelled', finished=time.time())
                write_json(location('jobs', ident) / 'manifest.json', m)
                self.wake.set(); return
            if m['status'] != 'running':
                raise ValueError('Job is not running')
            self.cancelled.add(ident)
            children = job.get('children', [])
        for child in children:
            try:
                self.cancel(child)
            except ValueError:
                pass
        if job['action'] in GROUP:
            return
        (location('jobs', ident) / 'cancel').touch()  # the worker stops cleanly on every OS
        threading.Thread(target=self._escalate, args=(ident,), daemon=True).start()

    def _escalate(self, ident, grace=60):
        """If a worker has not stopped after the grace period (e.g. stuck inside one long GPU
        kernel), terminate it; the sweep then marks its records as interrupted."""
        end = time.time() + (20 if self.jobs[ident]['action'] in INTERACTIVE else grace)
        while time.time() < end:
            if self.jobs[ident]['manifest']['status'] != 'running':
                return
            time.sleep(.5)
        with self.lock:
            proc = self.procs.get(ident)
            self.jobs[ident]['manifest']['cancel_forced'] = True
        if self.jobs[ident]['action'] in INTERACTIVE:
            self.chat.stop()
        elif proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()

    def unload(self):
        with self.lock:
            if self.chat_job:
                raise ValueError('A question is being answered; wait or cancel it first')
            slot, self.chat_slot = self.chat_slot, None
            if slot:
                self.busy[slot] = 'stopping'
        if slot:
            self._stop_chat(slot)
        else:
            self.chat.stop()

    def state(self):
        with self.lock:
            running = [i for i, j in self.jobs.items() if j['manifest'].get('status') == 'running']
            return {'running': running, 'queued': list(self.queue),
                    'slots': [{'slot': s, 'job': self.busy.get(s)} for s in self.slots],
                    'gpu_mode': self.gpu_mode, 'warm_worker': self.chat.alive(), 'warm_slot': self.chat_slot}

    def shutdown(self):
        self.chat.stop()
        for proc in list(self.procs.values()):
            if proc.poll() is None:
                proc.terminate()


def _progress(job):
    """Live progress of the run or report a job created (matched by the job id they record)."""
    for kind, name in [('runs', 'training'), ('reports', 'benchmark')]:
        for m in catalog(kind):
            if m.get('status') == 'running' and m.get('job') == job:
                p = location(kind, m['id']) / 'progress.json'
                if p.exists():
                    try:
                        return dict(read_json(p), kind=name, id=m['id'], model=m.get('model'))
                    except ValueError:
                        return None
    return None


def run_detail(ident):
    folder = location('runs', ident)
    out = read_json(folder / 'manifest.json')
    out['curve'] = read_curve(ident)
    if (folder / 'progress.json').exists():
        try:
            out['progress'] = read_json(folder / 'progress.json')
        except ValueError:
            pass
    out['resumable'] = out.get('status') != 'completed' and last_checkpoint(ident) is not None
    return out


def _upload(filename, data):
    name = os.path.basename(str(filename or 'upload.json')).strip() or 'upload.json'
    ident = new_id('upload')
    folder = config.STATE / 'uploads' / ident
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(base64.b64decode(data, validate=True))
    return ident, folder / name


def _uploaded(ident):
    files = list((config.STATE / 'uploads' / safe_id(ident)).glob('*'))
    if not files:
        raise ValueError('Upload not found; choose the file again')
    return files[0]


def serve(port=8765, demo=False):
    token = secrets.token_urlsafe(32)
    config.STATE.mkdir(parents=True, exist_ok=True)
    sweep_interrupted()
    jobs = Scheduler(demo)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def send(self, data, status=200, mime='application/json; charset=utf-8', filename=None, csp=CSP):
            if not isinstance(data, bytes): data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime); self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store'); self.send_header('X-Content-Type-Options', 'nosniff')
            if filename: self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
            self.send_header('Content-Security-Policy', csp)
            self.end_headers(); self.wfile.write(data)

        def guard(self, mutation=False):
            allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
            if self.headers.get('Host') not in allowed: raise PermissionError('Invalid host')
            origin = self.headers.get('Origin')
            if origin and origin not in {'http://' + x for x in allowed}: raise PermissionError('Invalid origin')
            if mutation and self.headers.get('X-BNQA-Token') != token: raise PermissionError('Invalid session token')

        def stream(self, ident, start):
            """Server-Sent Events: relay jobs/<id>/stream.jsonl to the browser as it grows."""
            folder = location('jobs', ident)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8'); self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff'); self.send_header('Content-Security-Policy', CSP)
            self.end_headers()
            pos, deadline, buf = start, time.time() + 3600, b''
            try:
                while time.time() < deadline:
                    path = folder / 'stream.jsonl'
                    chunk = b''
                    if path.exists():
                        with path.open('rb') as f:
                            f.seek(pos); chunk = f.read()
                        pos += len(chunk)
                    buf += chunk
                    *lines, buf = buf.split(b'\n')
                    for line in lines:
                        if line.strip():
                            self.wfile.write(b'data: ' + line + b'\n\n')
                            if b'"end": true' in line:
                                self.wfile.write(b'event: end\ndata: {}\n\n'); self.wfile.flush(); return
                    self.wfile.flush()
                    if not chunk:
                        status = read_json(folder / 'manifest.json').get('status')
                        if status not in ('queued', 'running'):
                            self.wfile.write(b'event: end\ndata: {}\n\n'); self.wfile.flush(); return
                        self.wfile.write(b': keep-alive\n\n'); self.wfile.flush()
                        time.sleep(.12)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def do_GET(self):
            try:
                self.guard()
                u = urlparse(self.path); path = u.path; q = parse_qs(u.query)
                if path == '/api/state':
                    reports = [{k: v for k, v in r.items() if k != 'results'} | {
                        'results': [{k: v for k, v in x.items() if k != 'predictions'} for x in r.get('results', [])]}
                        for r in catalog('reports')]
                    reports.sort(key=lambda r: r.get('created', 0))
                    job_list = sorted(catalog('jobs'), key=lambda j: j.get('created') or j.get('started') or 0)[-60:]
                    runs = sorted(catalog('runs'), key=lambda r: r.get('started', 0))
                    sched = jobs.state()
                    self.send({'token': token, 'demo': demo, 'models': MODELS, 'modes': MODES, 'mode_labels': MODE_LABELS,
                               'local_weights': sorted(model_paths()), 'datasets': catalog('datasets'),
                               'indexes': catalog('indexes'), 'runs': runs, 'reports': reports, 'jobs': job_list,
                               'active': (sched['running'] or [None])[-1], **sched}); return
                if path.startswith('/api/stream/'):
                    self.stream(safe_id(path.rsplit('/', 1)[1]), int(q.get('from', ['0'])[0] or 0)); return
                if path.startswith('/api/job/'):
                    ident = path.rsplit('/', 1)[1]
                    folder = location('jobs', ident)
                    out = read_json(folder / 'manifest.json')
                    if (folder / 'result.json').exists(): out['result'] = read_json(folder / 'result.json')
                    if (folder / 'output.log').exists():
                        with (folder / 'output.log').open('rb') as f:
                            f.seek(max(0, f.seek(0, 2) - 20000)); out['log'] = f.read().decode('utf-8', errors='replace')
                    if out.get('status') == 'running':
                        out['progress'] = _progress(ident)
                    self.send(out); return
                if path.startswith('/api/run/'):
                    self.send(run_detail(path.rsplit('/', 1)[1])); return
                if path.startswith('/api/dataset/') and path.endswith('/aligned'):
                    ident = path.split('/')[3]
                    self.send((location('datasets', ident) / 'aligned.json').read_bytes(), mime='application/json; charset=utf-8',
                              filename=f'{ident}_aligned.json'); return
                if path.startswith('/api/report/'):
                    ident = path.rsplit('/', 1)[1]; folder = location('reports', ident)
                    fmt = q.get('format', ['json'])[0]
                    files = {'json': 'manifest.json', 'csv': 'summary.csv', 'html': 'report.html', 'md': 'takeaways.md'}
                    if fmt not in files: raise ValueError('Invalid export format')
                    mime = {'json': 'application/json', 'csv': 'text/csv', 'html': 'text/html', 'md': 'text/markdown'}[fmt]
                    download = q.get('download', ['0'])[0] == '1'
                    self.send((folder / files[fmt]).read_bytes(), mime=mime + '; charset=utf-8',
                              filename=f'{ident}.{fmt}' if download else None,
                              csp=REPORT_CSP if fmt == 'html' else CSP); return
                if path not in STATIC: self.send({'error': 'Not found'}, 404); return
                file = ROOT / 'web' / STATIC[path]
                self.send(file.read_bytes(), mime=(mimetypes.guess_type(file.name)[0] or 'text/plain') + '; charset=utf-8')
            except PermissionError as e: self.send({'error': str(e)}, 403)
            except FileNotFoundError: self.send({'error': 'Not found'}, 404)
            except Exception as e: self.send({'error': str(e)}, 400)

        def do_POST(self):
            try:
                self.guard(True)
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 40 * 2**20: raise ValueError('Request body must be between 1 byte and 40 MiB')
                body = json.loads(self.rfile.read(length))
                if self.path == '/api/inspect':
                    upload, path = _upload(body.get('filename'), body.get('base64', ''))
                    self.send(dict(inspect(path, body.get('sheet') or None), upload=upload, filename=path.name)); return
                if self.path == '/api/import':
                    if body.get('upload'):
                        path = _uploaded(body['upload'])
                    else:
                        _, path = _upload(body.get('filename'), body.get('base64', ''))
                    mapping = {k: v for k, v in (body.get('mapping') or {}).items() if isinstance(v, str)}
                    for role, key in (('question', 'question'), ('answer', 'answer'), ('source', 'group')):
                        if body.get(key):  # older clients send single column names
                            mapping[role] = body[key]
                    seed = body.get('seed', 42)
                    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**31:
                        raise ValueError('seed must be a non-negative integer')
                    self.send(prepare(path, sheet=body.get('sheet') or None, seed=seed, mapping=mapping,
                                      latex=body.get('latex', 'keep'))); return
                if self.path == '/api/sample':
                    self.send(prepare(ROOT / 'data' / 'sample.json', seed=body.get('seed', 42))); return
                if self.path == '/api/jobs':
                    self.send(jobs.submit(body.get('action'), body.get('config', {})), 202); return
                if self.path == '/api/cancel':
                    jobs.cancel(safe_id(body.get('id') or body.get('job') or '')); self.send({'ok': True}); return
                if self.path == '/api/unload':
                    jobs.unload(); self.send({'ok': True}); return
                if self.path == '/api/combine':
                    self.send(combine_reports(body.get('reports'))); return
                self.send({'error': 'Not found'}, 404)
            except PermissionError as e: self.send({'error': str(e)}, 403)
            except Exception as e: self.send({'error': str(e)}, 400)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    slots = jobs.state()['slots']
    print(f'Bangla-English QA Lab: http://127.0.0.1:{port}  (workspace: {config.STATE}; '
          f'{"GPU slots: " + ", ".join(s["slot"] for s in slots) if jobs.gpu_mode else "CPU slot"})', flush=True)
    try:
        server.serve_forever()
    finally:
        jobs.shutdown(); server.server_close()
