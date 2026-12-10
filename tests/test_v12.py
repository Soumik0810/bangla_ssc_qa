"""Tests for version 1.2: column alignment, maths checking, statistics, sampling, resume,
cancellation watcher, scheduler and streaming. No model weights needed."""
import base64
import csv
import io
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from bnqa import config


class Temp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.old = config.STATE
        config.STATE = Path(self.tmp.name)

    def tearDown(self):
        config.STATE = self.old; self.tmp.cleanup()


class Schema(unittest.TestCase):
    def detect(self, raw, overrides=None):
        from bnqa.schema import flatten, detect
        rows, fmt = flatten(raw)
        d = detect(rows, overrides)
        return fmt, {k: v for k, v in d['mapping'].items() if v}

    def test_layouts(self):
        self.assertEqual(self.detect([{'instruction': 'Solve 2x=4', 'input': '', 'output': 'x = 2'}])[1],
                         {'question': 'question', 'answer': 'answer'})
        fmt, m = self.detect([{'messages': [{'role': 'user', 'content': '2+2 কত?'}, {'role': 'assistant', 'content': '৪'}]}])
        self.assertEqual((fmt, m['answer']), ('chat_messages', 'answer'))
        bn = [{'ক্রমিক': i, 'প্রশ্ন': f'x+{i}=10 হলে x কত?', 'সমাধান': f'x = 10 - {i} = {10-i}', 'উত্তর': str(10 - i), 'অধ্যায়': 'ক'} for i in range(5)]
        self.assertEqual(self.detect(bn)[1], {'id': 'ক্রমিক', 'question': 'প্রশ্ন', 'answer': 'সমাধান', 'final_answer': 'উত্তর', 'source': 'অধ্যায়'})
        odd = [{'col1': f'What is {i} + {i}?', 'col2': f'Add: {i} + {i} = {2*i}.\nSo {2*i}.', 'col3': str(2 * i)} for i in range(6)]
        self.assertEqual(self.detect(odd)[1], {'question': 'col1', 'answer': 'col2', 'final_answer': 'col3'})

    def test_override_and_errors(self):
        rows = [{'a': 'q?', 'b': 'long answer text'}]
        self.assertEqual(self.detect(rows, {'question': 'b', 'answer': 'a'})[1], {'question': 'b', 'answer': 'a'})
        with self.assertRaises(ValueError):
            self.detect(rows, {'question': 'missing'})


class Import(Temp):
    def write(self, name, rows, delimiter=';', encoding='utf-8'):
        buf = io.StringIO(); w = csv.writer(buf, delimiter=delimiter)
        for r in rows: w.writerow(r)
        f = config.STATE / name; f.write_text(buf.getvalue(), encoding=encoding); return f

    def test_semicolon_bangla_csv_derives_finals(self):
        from bnqa.data import prepare, inspect
        rows = [['ক্রমিক', 'প্রশ্ন', 'সমাধান', 'বোর্ড']] + [
            [i, f'যদি 3x + {i} = {3 * (i % 5 + 1) + i} হয়, x কত?', f'3x = {3 * (i % 5 + 1)}\nঅতএব x = {i % 5 + 1}', f'B{i % 4}'] for i in range(20)]
        f = self.write('bn.csv', rows)
        self.assertEqual(inspect(f)['mapping']['question'], 'প্রশ্ন')
        m = prepare(f)
        self.assertEqual(m['final_answers']['derived'], 20)
        aligned = json.loads((config.location('datasets', m['id']) / 'aligned.json').read_text(encoding='utf-8'))
        self.assertEqual(set(aligned[0]), {'id', 'Question_OCR', 'Answer_OCR', 'source_id', 'Question_Image', 'Answer_Image', 'final_answer', 'relevant_ids'})
        self.assertEqual(aligned[0]['final_answer'], '1')

    def test_utf16_tsv_and_latex_plain(self):
        from bnqa.data import prepare
        rows = [['problem', 'solution', 'exam']] + [[f'Find $\\frac{{{i}}}{{2}}$ of 4', f'$\\frac{{{i}}}{{2}} \\times 4 = {2*i}$', f'E{i % 3}'] for i in range(1, 13)]
        f = self.write('t.tsv', rows, '\t', 'utf-16')
        m = prepare(f, latex='plain')
        aligned = json.loads((config.location('datasets', m['id']) / 'aligned.json').read_text(encoding='utf-8'))
        self.assertNotIn('$', aligned[0]['Answer_OCR']); self.assertIn('×', aligned[0]['Answer_OCR'])


class Maths(unittest.TestCase):
    def test_latex_to_plain(self):
        from bnqa.mathtext import latex_to_plain as L
        self.assertEqual(L(r'$\frac{1}{2}$'), '1/2'); self.assertEqual(L(r'$x^{2}+1$'), 'x²+1')
        self.assertEqual(L(r'\(\sqrt{16}\)'), '√16'); self.assertEqual(L('no maths $5 here'), 'no maths $5 here')

    def test_equivalence(self):
        from bnqa.mathcheck import equivalent as E
        yes = [('1/2', '0.5'), ('০.৫', '1/2'), ('x = 3', '3'), (r'$\frac{1}{2}$', '.5'), ('0.33', '1/3'), ('2(x+1)', '2x+2'),
               ('x² - 1', '(x-1)(x+1)'), ('x=2, 3', '3 or 2'), ('±3', '3, -3'), ('100 cm', '1 m'), ('1 কিমি', '1000 মিটার'),
               ('50%', '0.5'), ('৳20', '20 টাকা'), ('√16', '4'), ('y=2x+1', '2x - y + 1 = 0')]
        for a, b in yes:
            self.assertTrue(E(a, b)['equal'], (a, b))
        for a, b in [('4', '5'), ('5 kg', '5 cm'), ('x=2', '2, 3'), ('2x+1', '2x+2')]:
            self.assertFalse(E(a, b)['equal'], (a, b))
        self.assertEqual(E('5', '5 cm')['unit'], 'missing')

    def test_hostile_input_is_bounded(self):
        from bnqa.mathcheck import equivalent as E
        t = time.perf_counter()
        for s in ['9^9^9^9', '(' * 500 + '1' + ')' * 500, 'x' * 10000, '__import__("os")', '1/0']:
            self.assertIn(E(s, '1')['equal'], (None, False))
        self.assertLess(time.perf_counter() - t, 2)

    def test_steps_and_question(self):
        from bnqa.mathcheck import check_steps, question_satisfied, fallback_final
        self.assertEqual(check_steps('Subtract 5: 2x = 11 - 5 = 6. Divide by 2: x = 3.', '3')['steps_ok'], 2)
        self.assertEqual(check_steps('উভয় পাশ থেকে 5 বিয়োগ করলে, 2x = 6। x = 3।', '3'), {'steps_checked': 1, 'steps_ok': 1, 'first_error': None})
        self.assertEqual(check_steps('2 + 2 = 5', None)['first_error'], '2 + 2 = 5')
        q = 'যদি 2x + 5 = 11 হয়, x এর মান নির্ণয় কর।'
        self.assertTrue(question_satisfied(q, '3')); self.assertFalse(question_satisfied(q, '4'))
        self.assertTrue(question_satisfied('Solve x^2 - 5x + 6 = 0', '2, 3'))
        self.assertEqual(fallback_final('2x = 6'), None); self.assertEqual(fallback_final('অতএব x = ৩।'), 'x = 3')

    def test_scores(self):
        from bnqa.metrics import scores
        s = scores('2x = 6\n<final>$x = 3$</final>', 'x = 3', '3', 'If 2x = 6, find x.')
        self.assertEqual((s['final_answer_equiv'], s['final_answer_exact'], s['question_satisfied'], s['final_tag_rate']), (1., 0., 1., 1.))
        self.assertEqual(scores('উত্তর: 1/2', 'half', '0.5')['final_answer_equiv'], 1.)


class Stats(unittest.TestCase):
    def test_intervals_and_sign_test(self):
        from bnqa.stats import bootstrap_ci, paired_ci, sign_test, mean_sd
        ci = bootstrap_ci([1, 0, 1, 1, 0, 1, 0, 1, 1, 1])
        self.assertTrue(ci['lo'] <= ci['mean'] <= ci['hi']); self.assertEqual(ci, bootstrap_ci([1, 0, 1, 1, 0, 1, 0, 1, 1, 1]))
        self.assertIsNone(bootstrap_ci([1]))
        self.assertAlmostEqual(sign_test(12, 3), 0.03515625); self.assertEqual(sign_test(0, 0), 1.)
        self.assertEqual(paired_ci({'a': 0, 'b': 0}, {'a': 1, 'b': 1})['mean'], 1)
        self.assertAlmostEqual(mean_sd([1, 3])['sd'], 1.4142135, places=5)


class FakeEngine:
    """Test double: answers '<final>3</final>' or '<final>4</final>' by seed; can raise after N calls."""
    calls = 0
    fail_after = None

    def generate(self, model, mode, question, dataset, adapter=None, sources=None, quantization='none', device='auto',
                 max_new_tokens=256, context_limit=2048, temperature=0., seed=42, base_revision=None, on_text=None, stop_event=None,
                 repetition_penalty=1.0):
        FakeEngine.calls += 1
        if FakeEngine.fail_after is not None and FakeEngine.calls > FakeEngine.fail_after:
            raise KeyboardInterrupt('cancelled')
        answer = f'x = {3 if seed % 3 else 4}\n<final>{3 if seed % 3 else 4}</final>'
        if on_text: on_text(answer)
        return {'answer': answer, 'sources': sources or [], 'generation_seconds': .01, 'load_seconds': 0, 'output_tokens': 3,
                'tokens_per_second': 300, 'peak_gpu_gib': None, 'hit_output_limit': False, 'takeaways': [], 'model': model, 'mode': mode}

    def unload(self): pass


class Benchmarks(Temp):
    def setUp(self):
        super().setUp()
        from bnqa.data import prepare
        self.ds = prepare(config.ROOT / 'data' / 'sample.json')['id']
        for model in ('qwen3_06b', 'gemma3_1b'):
            config.write_json(config.location('runs', 'test_' + model) / 'manifest.json',
                              {'id': 'test_' + model, 'model': model, 'dataset': self.ds, 'status': 'completed'})
        FakeEngine.calls, FakeEngine.fail_after = 0, None

    def run_bench(self, **kw):
        from bnqa.workflow import benchmark
        with patch('bnqa.workflow.Engine', FakeEngine):
            return benchmark(dict({'dataset': self.ds, 'combos': [['qwen3_06b', 'raw'], ['qwen3_06b', 'finetuned']]}, **kw))

    def test_samples_vote_ci_and_comparisons(self):
        out = self.run_bench(samples=3)
        full = config.read_json(config.location('reports', out['id']) / 'manifest.json')
        r = full['results'][0]
        self.assertEqual(full['sampling_temperature'], .7)
        self.assertIn('vote_equiv', r['metrics']); self.assertIn('pass_at_k', r['metrics'])
        self.assertIn('final_answer_equiv', r['ci'])
        self.assertEqual(len(r['predictions'][0]['samples']), 3)
        self.assertEqual(full['primary_metric'], 'final_answer_equiv')
        self.assertEqual(len(full['comparisons']), 1)
        html = (config.location('reports', out['id']) / 'report.html').read_text(encoding='utf-8')
        self.assertIn('BNQA.renderAnswer', html); self.assertIn('Paired comparisons', html)

    def test_resume_after_interruption(self):
        FakeEngine.fail_after = 3
        from bnqa.workflow import benchmark
        with self.assertRaises(KeyboardInterrupt):
            self.run_bench()
        rid = [r for r in config.catalog('reports')][0]['id']
        rep = config.read_json(config.location('reports', rid) / 'manifest.json')
        self.assertEqual((rep['status'], rep['resumable']), ('cancelled', True))
        FakeEngine.fail_after, FakeEngine.calls = None, 0
        with patch('bnqa.workflow.Engine', FakeEngine):
            out = benchmark({}, resume=rid)
        n = len(rep['test_ids'])
        self.assertEqual(out['status'], 'completed')
        self.assertEqual(FakeEngine.calls, 2 * n - 3, 'answered questions must not be repeated')
        self.assertTrue(all(r['metrics']['final_answer_equiv_n'] == n for r in out['results']))

    def test_combine_reports(self):
        from bnqa.workflow import combine_reports
        a, b = self.run_bench(), self.run_bench(seed=1)
        out = combine_reports([a['id'], b['id']])
        self.assertEqual(out['metric'], 'final_answer_equiv'); self.assertEqual(out['rows'][0]['n'], 2)
        with self.assertRaises(ValueError):
            combine_reports([a['id']])


class CancelAndScheduler(Temp):
    def test_cancel_watch_interrupts_main_thread(self):
        from bnqa.cli import CancelWatch
        folder = config.location('jobs', 'job_w'); folder.mkdir(parents=True)
        watch = CancelWatch(folder)
        threading.Timer(.3, lambda: (folder / 'cancel').touch()).start()
        with self.assertRaises(KeyboardInterrupt):
            for _ in range(100): time.sleep(.05)
        self.assertTrue(watch.stop.is_set()); watch.close()

    def test_gpu_slots_queue_and_cancel(self):
        from bnqa import server
        started = []
        with patch.dict(os.environ, {'BNQA_GPUS': '0,1'}), \
                patch.object(server.Scheduler, '_start_process', lambda self, ident, slots: (self._mark_running(ident, slots), started.append((ident, slots)))):
            s = server.Scheduler()
            ids = [s.submit('train', {'model': 'qwen3_06b', 'dataset': 'x'})['id'] for _ in range(3)]
            big = s.submit('benchmark', {'dataset': 'x', 'gpus': 2})['id']
            for _ in range(40):
                if len(started) >= 2: break
                time.sleep(.05)
            self.assertEqual(sorted(sl for _, (sl,) in started), ['0', '1'])
            st = s.state(); self.assertEqual(st['queued'], [ids[2], big])
            s.cancel(ids[2])  # queued: dropped immediately
            self.assertEqual(config.read_json(config.location('jobs', ids[2]) / 'manifest.json')['status'], 'cancelled')
            s._finish(ids[0], 0); s._finish(ids[1], 0)
            for _ in range(40):
                if len(started) == 3: break
                time.sleep(.05)
            self.assertEqual(started[2], (big, ['0', '1']), 'a two-GPU job waits for both slots')

    def test_targeted_sweep(self):
        from bnqa.server import sweep_interrupted
        for i, job in enumerate(['job_a', 'job_b']):
            config.write_json(config.location('runs', f'run_{i}') / 'manifest.json', {'id': f'run_{i}', 'status': 'running', 'job': job})
        sweep_interrupted('job_a')
        self.assertEqual([config.read_json(config.location('runs', f'run_{i}') / 'manifest.json')['status'] for i in range(2)],
                         ['interrupted', 'running'])


class HTTP(Temp):
    def setUp(self):
        super().setUp()
        import socket
        from bnqa.server import serve
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0)); self.port = s.getsockname()[1]
        os.environ['BNQA_HOME'] = str(config.STATE)
        threading.Thread(target=serve, args=(self.port, True), daemon=True).start()
        self.base = f'http://127.0.0.1:{self.port}'
        for _ in range(100):
            try:
                self.token = self.get('/api/state')['token']; break
            except OSError:
                time.sleep(.05)

    def get(self, path, raw=False):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            data = r.read(); return data if raw else json.loads(data)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, json.dumps(body).encode(), {'Content-Type': 'application/json', 'X-BNQA-Token': self.token})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def test_inspect_import_aligned_and_stream(self):
        rows = [{'problem': f'যদি x + {i} = {i + 5} হয়, x কত?', 'solution': f'x = {i + 5} - {i} = 5', 'board': f'B{i % 4}'} for i in range(15)]
        b64 = base64.b64encode(json.dumps(rows, ensure_ascii=False).encode()).decode()
        det = self.post('/api/inspect', {'filename': 'x.json', 'base64': b64})
        self.assertEqual((det['mapping']['question'], det['mapping']['answer'], det['mapping']['source']), ('problem', 'solution', 'board'))
        ds = self.post('/api/import', {'upload': det['upload'], 'mapping': det['mapping'], 'seed': 7})
        self.assertEqual(ds['seed'], 7)
        self.assertEqual(len(self.get(f'/api/dataset/{ds["id"]}/aligned')), 15)
        ix = self.post('/api/jobs', {'action': 'index', 'config': {'dataset': ds['id']}})['id']
        for _ in range(200):
            if self.get('/api/job/' + ix)['status'] not in ('queued', 'running'): break
            time.sleep(.05)
        index = self.get('/api/job/' + ix)['result']['id']
        chat = self.post('/api/jobs', {'action': 'chat', 'config': {'dataset': ds['id'], 'index': index, 'mode': 'rag_raw', 'question': 'x + 2 = 7?'}})['id']
        stream = self.get('/api/stream/' + chat, raw=True).decode()
        self.assertIn('DEMO', stream); self.assertIn('event: end', stream)
        self.assertIn('slots', self.get('/api/state'))
        for path in ('/render.js', '/vendor/katex/katex.min.js'):
            self.assertGreater(len(self.get(path, raw=True)), 1000)


if __name__ == '__main__':
    unittest.main()


class Step1Changes(unittest.TestCase):
    def test_prompt_v3_is_subject_neutral_and_old_versions_unchanged(self):
        from bnqa.engine import user_content, PROMPT_VERSION
        self.assertEqual(PROMPT_VERSION, 3)
        v3 = user_content('জীববৈচিত্র্য কাকে বলে?', None, 3)
        self.assertNotIn('mathematics tutor', v3)
        self.assertIn('do not use <final>', v3)
        self.assertIn('careful mathematics tutor', user_content('2x = 4', None, 2))

    def test_repetition_penalty_validated(self):
        from bnqa.workflow import validate
        validate({'repetition_penalty': 1.1})
        with self.assertRaises(ValueError):
            validate({'repetition_penalty': 0.5})
        with self.assertRaises(ValueError):
            validate({'repetition_penalty': 3})
