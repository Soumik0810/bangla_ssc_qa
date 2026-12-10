import csv
import html
import io
import json
import os
import platform
import time
import uuid
from .config import ROOT, MODELS, MODES, MODE_LABELS, catalog, location, read_json, write_json, safe_id
from .data import split_rows
from .engine import Engine, adapter_manifest
from .retrieval import Retriever, build_index
from .metrics import scores, aggregate, final_of, FIELDS, METRICS_VERSION
from .mathcheck import equivalent
from .stats import bootstrap_ci, paired_ci, sign_test, mean_sd
from .insights import benchmark_takeaways, compare_takeaways, combined_takeaways, _paired

# Raw and RAG+raw share the base model; the adapter is attached once for the fine-tuned pair.
LOAD_ORDER = ['raw', 'rag_raw', 'finetuned', 'rag_finetuned']
CANONICAL = {(m, mode): i for i, (m, mode) in enumerate((m, mode) for m in MODELS for mode in MODES)}
# Headline metric, most meaningful first: mathematical equivalence, strict final match, token F1.
PRIMARY_ORDER = ['final_answer_equiv', 'final_answer_exact', 'token_f1']
CI_FIELDS = ['final_answer_equiv', 'final_answer_exact', 'token_f1', 'question_satisfied', 'step_accuracy',
             'vote_equiv', 'pass_at_k', 'script_match']
PAIRS = [('raw', 'finetuned', 'Fine-tuning'), ('raw', 'rag_raw', 'RAG'),
         ('finetuned', 'rag_finetuned', 'RAG on top of fine-tuning'), ('raw', 'rag_finetuned', 'RAG + fine-tuning')]


def new_id(prefix): return prefix + '_' + uuid.uuid4().hex[:16]


def validate(c):
    if c.get('model', 'qwen3_06b') not in MODELS: raise ValueError('Unknown model')
    if c.get('mode', 'raw') not in MODES: raise ValueError('Unknown mode')
    for field, lo, hi in [('epochs', 1, 100), ('batch_size', 1, 32), ('rank', 1, 128), ('max_length', 64, 32768),
                          ('max_new_tokens', 1, 8192), ('context_limit', 128, 131072), ('top_k', 1, 20),
                          ('grad_accum', 1, 256), ('limit', 0, 1000000), ('seed', 0, 2**31 - 1),
                          ('samples', 1, 20), ('gpus', 1, 16), ('checkpoint_steps', 0, 10**7)]:
        if field in c and (not isinstance(c[field], int) or isinstance(c[field], bool) or not lo <= c[field] <= hi):
            raise ValueError(f'{field} must be an integer from {lo} to {hi}')
    if not 0 <= c.get('temperature', 0.) <= 2: raise ValueError('temperature must be between 0 and 2')
    if not 1 <= c.get('repetition_penalty', 1.1) <= 2: raise ValueError('repetition_penalty must be between 1 and 2')
    if not 1e-7 <= c.get('learning_rate', 2e-4) <= .01: raise ValueError('Invalid learning rate')
    if c.get('device', 'auto') not in {'auto', 'cuda', 'cpu'}: raise ValueError('Unknown device')
    if c.get('quantization', 'none') not in {'none', '4bit'}: raise ValueError('Unknown quantization')
    if c.get('lora_targets', 'attention') not in {'attention', 'all_linear'}: raise ValueError('Unknown LoRA targets')
    if 'combos' in c and c['combos'] is not None:
        if not isinstance(c['combos'], list) or not c['combos'] or any(
                not isinstance(x, (list, tuple)) or len(x) != 2 or x[0] not in MODELS or x[1] not in MODES for x in c['combos']):
            raise ValueError('combos must be a non-empty list of [model, mode] pairs')
    for key, allowed in [('models', MODELS), ('modes', MODES)]:
        if key in c and (not isinstance(c[key], list) or any(x not in allowed for x in c[key])):
            raise ValueError(f'Invalid {key}')
    for key in ('run', 'report'):
        if c.get(key) is not None:
            safe_id(c[key])
    if 'reports' in c and (not isinstance(c['reports'], list) or not all(isinstance(x, str) for x in c['reports'])):
        raise ValueError('reports must be a list of report ids')


def latest_adapters(dataset, overrides=None):
    """Newest completed adapter per model for this dataset, plus the base revision each was trained on."""
    runs = [r for r in catalog('runs') if r.get('status') == 'completed' and r.get('dataset') == dataset]
    runs.sort(key=lambda r: r.get('finished') or location('runs', r['id']).stat().st_mtime)
    adapters = {r['model']: r['id'] for r in runs}
    adapters.update({k: v for k, v in (overrides or {}).items() if v})
    revisions = {m: adapter_manifest(a, m, dataset).get('base_revision') for m, a in adapters.items()}
    return adapters, revisions


def infer(c, engine=None, retriever=None, demo=False, on_text=None, stop_event=None):
    validate(c)
    question = c.get('question', '').strip()
    if not question or len(question) > 40000: raise ValueError('Question required; maximum 40,000 characters')
    start = time.perf_counter()
    sources = []
    rag = c['mode'].startswith('rag_')
    if rag or demo:
        if not c.get('index'): raise ValueError('Build and select a RAG index first')
        retriever = retriever or Retriever(c['index'], c['dataset'])
        sources = retriever.search(question, c.get('top_k', 3))
    retrieval_s = time.perf_counter() - start
    if demo:
        answer = ('DEMO: retrieved excerpt only. No LLM was loaded or fine-tuned.\n\n' +
                  (sources[0]['text'] if sources else 'No lexical match found.'))
        if on_text:
            on_text(answer)
        return {'demo': True, 'model': c.get('model'), 'mode': c['mode'], 'question': question, 'answer': answer,
                'sources': sources, 'takeaways': ['This preview tests import, retrieval, and the interface. It is not a model result.']}
    engine = engine or Engine()
    out = engine.generate(c['model'], c['mode'], question, c['dataset'], c.get('adapter'), sources,
                          c.get('quantization', 'none'), c.get('device', 'auto'), c.get('max_new_tokens', 256),
                          c.get('context_limit', 2048), c.get('temperature', 0.), c.get('seed', 42), c.get('base_revision'),
                          on_text=on_text, stop_event=stop_event,
                          repetition_penalty=c.get('repetition_penalty', 1.1))
    out.update(retrieval_seconds=retrieval_s, total_seconds=time.perf_counter() - start, question=question)
    return out


def _plan(models, modes, combos=None):
    """Execution order: each model once, its modes in load order (so every model loads once)."""
    wanted = {tuple(x) for x in combos} if combos else {(m, mode) for m in models for mode in modes}
    return [(m, mode) for m in MODELS for mode in LOAD_ORDER if (m, mode) in wanted]


def _skip_reason(model, mode, adapters, retriever):
    if mode in {'finetuned', 'rag_finetuned'} and model not in adapters:
        return 'No completed adapter for this model and dataset. Train it first.'
    if mode.startswith('rag') and not retriever:
        return 'No RAG index selected'
    return None


def compare(c, progress=None, engine=None, demo=False, stream=None, stop_event=None):
    """One question, several combinations. stream(event) receives live text per combination."""
    validate(c)
    question = c.get('question', '').strip()
    if not question: raise ValueError('Question required')
    models, modes = c.get('models') or [c.get('model', 'qwen3_06b')], c.get('modes') or MODES
    adapters, revisions = latest_adapters(c['dataset'], c.get('adapters'))
    retriever = Retriever(c['index'], c['dataset']) if c.get('index') else None
    engine = engine or Engine()
    results, plan = [], _plan(models, modes, c.get('combos'))
    for i, (model, mode) in enumerate(plan):
        label = f'{model} / {MODE_LABELS[mode]}'
        if progress: progress(f'{label} ({i + 1}/{len(plan)})')
        reason = _skip_reason(model, mode, adapters, retriever)
        if reason and not demo:
            results.append({'model': model, 'mode': mode, 'status': 'skipped', 'reason': reason}); continue
        if stream: stream({'k': i, 'label': label, 'start': True})
        on_text = (lambda t, i=i: stream({'k': i, 't': t})) if stream else None
        try:
            out = infer(dict(c, model=model, mode=mode, adapter=adapters.get(model), base_revision=revisions.get(model)),
                        engine, retriever, demo, on_text, stop_event)
            results.append(dict(out, status='completed'))
        except Exception as exc:
            results.append({'model': model, 'mode': mode, 'status': 'failed', 'reason': str(exc)})
        if not demo and i + 1 < len(plan) and plan[i + 1][0] != model:
            engine.unload()
    results.sort(key=lambda r: CANONICAL[(r['model'], r['mode'])])
    return {'question': question, 'results': results, 'takeaways': compare_takeaways(results, question), 'demo': demo}


# ------------------------------------------------------------------ benchmark
def primary_metric(results):
    done = [r for r in results if r.get('status') == 'completed']
    for m in PRIMARY_ORDER:
        if done and all(m in r.get('metrics', {}) for r in done):
            return m
    return 'token_f1'


def _vote(outs, reference_final):
    """Self-consistency: group sampled final answers by mathematical equivalence, take the largest group."""
    finals = [final_of(o['answer'])[0] for o in outs]
    groups = []
    for f in finals:
        if not f:
            continue
        for g in groups:
            if equivalent(f, g[0])['equal']:
                g.append(f); break
        else:
            groups.append([f])
    if not groups:
        return {'vote': None, 'sample_agreement': 0.}
    best = max(groups, key=len)
    out = {'vote': best[0], 'sample_agreement': len(best) / len(outs)}
    if reference_final:
        out['vote_equiv'] = float(bool(equivalent(best[0], reference_final)['equal']))
        out['pass_at_k'] = float(any(o.get('final_answer_equiv') for o in outs))
    return out


def _answer_question(row, settings, samples, engine, retriever, stop_event):
    outs = []
    for j in range(samples):
        out = infer(dict(settings, seed=settings.get('seed', 42) + j), engine, retriever, stop_event=stop_event)
        out.update(scores(out['answer'], row['answer'], row.get('final_answer', ''), row['question']))
        outs.append(out)
    pred = dict(outs[0])
    if samples > 1:
        # Per-question score = mean over samples (the expected score of one sampled answer).
        for k in FIELDS:
            vals = [o[k] for o in outs if isinstance(o.get(k), (int, float)) and not isinstance(o.get(k), bool)]
            if vals:
                pred[k] = sum(vals) / len(vals)
        pred.update(_vote(outs, row.get('final_answer', '')))
        pred['samples'] = [{'answer': o['answer'], 'final': final_of(o['answer'])[0],
                            'final_answer_equiv': o.get('final_answer_equiv'), 'token_f1': o['token_f1']} for o in outs]
    pred.update(id=row['id'], reference=row['answer'], script=row['script'], final_reference=row.get('final_answer', ''),
                truncated=sum(float(o['hit_output_limit']) for o in outs) / len(outs))
    return pred


def _partial(folder, model, mode):
    return folder / 'partial' / f'{model}__{mode}.jsonl'


def _read_partial(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut off by an interruption; that question is answered again
    return rows


def _confidence(preds):
    ci = {}
    for m in CI_FIELDS:
        b = bootstrap_ci([p[m] for p in preds if isinstance(p.get(m), (int, float))])
        if b:
            ci[m] = {'lo': b['lo'], 'hi': b['hi'], 'n': b['n']}
    return ci


def comparisons(report):
    """Paired effect of each mode change per model: mean difference, 95% CI, wins/losses, sign-test p."""
    metric = primary_metric(report['results'])
    by = {(r['model'], r['mode']): r for r in report['results'] if r['status'] == 'completed'}
    out = []
    for model in dict.fromkeys(r['model'] for r in report['results']):
        for a, b, what in PAIRS:
            if (model, a) in by and (model, b) in by:
                pa = {p['id']: p.get(metric) for p in by[(model, a)]['predictions']}
                pb = {p['id']: p.get(metric) for p in by[(model, b)]['predictions']}
                ci = paired_ci(pa, pb)
                better, worse, tied = _paired(by[(model, a)]['predictions'], by[(model, b)]['predictions'], metric)
                out.append({'model': model, 'from': a, 'to': b, 'what': what, 'metric': metric,
                            'mean_diff': ci['mean'] if ci else None, 'lo': ci['lo'] if ci else None,
                            'hi': ci['hi'] if ci else None, 'better': better, 'worse': worse, 'tied': tied,
                            'p_sign': sign_test(better, worse)})
    return out


def benchmark(c, progress=None, engine=None, stop_event=None, resume=None):
    """Evaluate combinations on the held-out test split. With resume=<report id>, continue a report
    that was interrupted: finished combinations and already-answered questions are kept."""
    say = progress or (lambda s: None)
    if resume:
        folder = location('reports', resume)
        report = read_json(folder / 'manifest.json')
        if report.get('status') == 'completed':
            raise ValueError('This benchmark already completed')
        c = report['config']
        by_id = {r['id']: r for r in split_rows(c['dataset'], 'test')}
        rows = [by_id[i] for i in report['test_ids']]
        report.update(status='running', resumes=report.get('resumes', 0) + 1, job=os.environ.get('BNQA_JOB_ID'))
        report.pop('error', None)
    else:
        validate(c)
        rows = split_rows(c['dataset'], 'test')
        if c.get('limit', 0): rows = rows[:c['limit']]
    models = c.get('models') or list(MODELS)
    modes = c.get('modes') or MODES
    plan = _plan(models, modes, c.get('combos'))
    adapters, revisions = latest_adapters(c['dataset'], (report.get('adapters') if resume else c.get('adapters')))
    samples = c.get('samples', 1)
    temperature = c.get('temperature', 0.) if samples > 1 else 0.
    notes = []
    if samples > 1 and temperature == 0:
        temperature = .7
        notes.append('Several samples per question need sampling; temperature 0.7 was used.')
    if not resume:
        ident = new_id('report')
        folder = location('reports', ident)
        report = {'id': ident, 'dataset': c['dataset'], 'config': c, 'test_ids': [r['id'] for r in rows],
                  'adapters': {m: adapters[m] for m in dict.fromkeys(m for m, _ in plan) if m in adapters},
                  'dataset_sha256': read_json(location('datasets', c['dataset']) / 'manifest.json')['sha256'],
                  'platform': platform.platform(), 'results': [], 'created': time.time(), 'status': 'running',
                  'samples': samples, 'sampling_temperature': temperature, 'notes': notes,
                  'dataset_seed': read_json(location('datasets', c['dataset']) / 'manifest.json').get('seed'),
                  'metrics_version': METRICS_VERSION, 'job': os.environ.get('BNQA_JOB_ID')}
    write_json(folder / 'manifest.json', report)
    finished = {(r['model'], r['mode']): r for r in report['results'] if r['status'] in ('completed', 'skipped')}
    report['results'] = list(finished.values())
    engine = engine or Engine()
    retriever = Retriever(c['index'], c['dataset']) if c.get('index') and any(m.startswith('rag') for _, m in plan) else None
    total = len(plan) * len(rows)
    done_q = len(finished) * len(rows)
    try:
        for k, (model, mode) in enumerate(plan):
            if (model, mode) in finished:
                continue
            label = f'{model} / {MODE_LABELS[mode]}'
            result = {'model': model, 'mode': mode, 'status': 'running'}
            reason = _skip_reason(model, mode, adapters, retriever)
            if reason:
                result.update(status='skipped', reason=reason)
            else:
                path = _partial(folder, model, mode)
                path.parent.mkdir(parents=True, exist_ok=True)
                preds = [p for p in _read_partial(path) if p.get('id') in set(report['test_ids'])]
                answered = {p['id'] for p in preds}
                try:
                    settings = dict(c, model=model, mode=mode, adapter=adapters.get(model),
                                    temperature=temperature, base_revision=revisions.get(model))
                    for n, row in enumerate(rows):
                        if row['id'] in answered:
                            continue
                        say(f'{label}: question {n + 1}/{len(rows)}' + (f' × {samples} samples' if samples > 1 else ''))
                        pred = _answer_question(dict(row), dict(settings, question=row['question']), samples,
                                                engine, retriever, stop_event)
                        if mode.startswith('rag') and row['relevant_ids']:
                            retrieved = [s['row_id'] for s in pred['sources']]
                            relevant = set(row['relevant_ids'])
                            pred['retrieval_recall'] = len(set(retrieved) & relevant) / len(relevant)
                            pred['retrieval_mrr'] = next((1 / (i + 1) for i, rid in enumerate(retrieved) if rid in relevant), 0.)
                        with path.open('a', encoding='utf-8') as f:  # one line per question: resumable
                            f.write(json.dumps(pred, ensure_ascii=False) + '\n')
                        preds.append(pred)
                        write_json(folder / 'progress.json', {'done': done_q + len(preds), 'total': total, 'current': label})
                    order = {i: n for n, i in enumerate(report['test_ids'])}
                    preds.sort(key=lambda p: order[p['id']])
                    result.update(status='completed', predictions=preds, metrics=aggregate(preds), ci=_confidence(preds),
                                  script_metrics={s: dict(aggregate([p for p in preds if p['script'] == s]),
                                                          ci=_confidence([p for p in preds if p['script'] == s]))
                                                  for s in sorted({r['script'] for r in rows})})
                except Exception as exc:
                    result.update(status='failed', reason=str(exc))
            done_q += len(rows)
            write_json(folder / 'progress.json', {'done': done_q, 'total': total, 'current': label})
            if k + 1 == len(plan) or plan[k + 1][0] != model:
                engine.unload()
            report['results'].append(result)
            write_json(folder / 'manifest.json', report)
    except KeyboardInterrupt:
        report.update(status='cancelled', finished=time.time(), resumable=True)
        write_json(folder / 'manifest.json', report)
        raise
    report['results'].sort(key=lambda r: CANONICAL[(r['model'], r['mode'])])
    report['primary_metric'] = primary_metric(report['results'])
    report['comparisons'] = comparisons(report)
    report.update(status='completed', finished=time.time(), resumable=False, takeaways=benchmark_takeaways(report),
                  completed_combinations=sum(r['status'] == 'completed' for r in report['results']),
                  requested_combinations=len(plan))
    write_json(folder / 'manifest.json', report)
    export_report(folder, report)
    return summarize_report(report)


def summarize_report(report):
    """Report without per-question predictions, small enough for job results and listings."""
    return {k: v for k, v in report.items() if k != 'results'} | {
        'results': [{k: v for k, v in r.items() if k != 'predictions'} for r in report['results']]}


def combine_reports(ids):
    """Mean ± SD across reports, e.g. the same benchmark on datasets imported with different split seeds."""
    if not ids or len(ids) < 2:
        raise ValueError('Select at least two completed reports')
    reports = [read_json(location('reports', safe_id(i)) / 'manifest.json') for i in ids]
    if any(r.get('status') != 'completed' for r in reports):
        raise ValueError('All selected reports must be completed')
    metric = next((m for m in PRIMARY_ORDER if all(all(m in r.get('metrics', {}) for r in rep['results']
                                                       if r['status'] == 'completed') for rep in reports)), 'token_f1')
    table = {}
    for rep in reports:
        for r in rep['results']:
            if r['status'] == 'completed' and metric in r.get('metrics', {}):
                table.setdefault((r['model'], r['mode']), []).append(r['metrics'][metric])
    rows = [dict(model=m, mode=mode, values=v, **mean_sd(v)) for (m, mode), v in
            sorted(table.items(), key=lambda x: CANONICAL[x[0]])]
    out = {'metric': metric, 'reports': [{'id': r['id'], 'dataset': r['dataset'], 'dataset_seed': r.get('dataset_seed'),
                                          'questions': len(r['test_ids'])} for r in reports], 'rows': rows}
    out['takeaways'] = combined_takeaways(out)
    return out


# ------------------------------------------------------------------ report files
def _cell_color(v, lo, hi):
    if hi <= lo:
        return 'hsl(160,12%,84%)'  # all values equal: neutral, never implies a winner
    t = (v - lo) / (hi - lo)
    return f'hsl({int(10 + 130 * t)},55%,{int(88 - 22 * t)}%)'


def _asset(path):
    p = ROOT / 'web' / path
    return p.read_text(encoding='utf-8') if p.exists() else ''


def export_report(folder, report):
    flat = []
    for r in report['results']:
        row = dict(model=r['model'], mode=r['mode'], status=r['status'], reason=r.get('reason', ''),
                   **{k: v for k, v in r.get('metrics', {}).items() if not k.endswith('_n')})
        for m, ci in r.get('ci', {}).items():
            row[m + '_ci_low'], row[m + '_ci_high'] = ci['lo'], ci['hi']
        flat.append(row)
    fields = list(dict.fromkeys(k for r in flat for k in r))
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields); writer.writeheader(); writer.writerows(flat)
    (folder / 'summary.csv').write_text(buf.getvalue(), encoding='utf-8-sig')
    (folder / 'takeaways.md').write_text('# Key takeaways — ' + report['id'] + '\n\n' +
                                         '\n'.join('- ' + t for t in report.get('takeaways', [])) + '\n', encoding='utf-8')
    e = html.escape
    done = [r for r in report['results'] if r['status'] == 'completed']
    metric = report.get('primary_metric') or primary_metric(report['results'])
    vals = [r['metrics'][metric] for r in done if metric in r['metrics']]
    lo, hi = (min(vals), max(vals)) if vals else (0, 1)
    grid = {(r['model'], r['mode']): r for r in report['results']}
    models = list(dict.fromkeys(r['model'] for r in report['results']))
    modes = [m for m in MODES if any(r['mode'] == m for r in report['results'])]
    h = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         '<title>Benchmark ', e(report['id']), '</title><style>',
         'body{font:15px/1.6 "Segoe UI","Noto Sans Bengali","Nirmala UI",system-ui,sans-serif;max-width:1100px;margin:auto;padding:24px;color:#10312b}',
         'table{border-collapse:collapse;width:100%;margin:10px 0 24px}th,td{border-bottom:1px solid #d3dfda;padding:7px 9px;text-align:left}',
         'td.num{text-align:right;font-variant-numeric:tabular-nums}.wrap{overflow-x:auto}small{color:#56706a}',
         '.md p{margin:0 0 8px}.md ul,.md ol{margin:0 0 8px 20px;padding:0}.final{display:inline-block;background:#e3f1ec;',
         'border-radius:6px;padding:2px 10px;font-weight:600;margin-top:4px}pre{white-space:pre-wrap}details{margin:8px 0}',
         '</style><h1>Benchmark report</h1>',
         f'<p><small>{e(report["id"])} · dataset {e(report["dataset"])} · {len(report["test_ids"])} test questions · '
         f'{report.get("samples", 1)} sample(s) per question · {time.strftime("%Y-%m-%d %H:%M", time.localtime(report.get("finished", time.time())))}'
         '</small></p><h2>Key takeaways</h2><ul>']
    h += [f'<li>{e(t)}</li>' for t in report.get('takeaways', [])]
    h.append(f'</ul><h2>{e(metric)} (95% confidence interval)</h2><div class="wrap"><table><tr><th>Model</th>')
    h += [f'<th>{e(MODE_LABELS[m])}</th>' for m in modes]
    h.append('</tr>')
    for model in models:
        h.append('<tr><th>' + e(model) + '</th>')
        for mode in modes:
            r = grid.get((model, mode))
            if r and r['status'] == 'completed' and metric in r['metrics']:
                v = r['metrics'][metric]; ci = r.get('ci', {}).get(metric)
                band = f'<br><small>{ci["lo"]:.3f}–{ci["hi"]:.3f}</small>' if ci else ''
                h.append(f'<td class="num" style="background:{_cell_color(v, lo, hi)}">{v:.3f}{band}</td>')
            else:
                h.append(f'<td><small>{e(r["status"] if r else "—")}</small></td>')
        h.append('</tr>')
    if report.get('comparisons'):
        h.append('</table></div><h2>Paired comparisons</h2><div class="wrap"><table><tr><th>Model</th><th>Change</th>'
                 '<th>Mean difference</th><th>95% CI</th><th>Better / worse / tied</th><th>Sign test p</th></tr>')
        for cmp in report['comparisons']:
            ci = f'{cmp["lo"]:+.3f} to {cmp["hi"]:+.3f}' if cmp['lo'] is not None else '—'
            md = f'{cmp["mean_diff"]:+.3f}' if cmp['mean_diff'] is not None else '—'
            h.append(f'<tr><td>{e(cmp["model"])}</td><td>{e(MODE_LABELS[cmp["from"]])} → {e(MODE_LABELS[cmp["to"]])}</td>'
                     f'<td class="num">{md}</td><td class="num">{ci}</td>'
                     f'<td class="num">{cmp["better"]} / {cmp["worse"]} / {cmp["tied"]}</td><td class="num">{cmp["p_sign"]:.3f}</td></tr>')
    cols = ['token_f1', 'final_answer_exact', 'final_answer_equiv', 'unit_ok', 'step_accuracy', 'question_satisfied',
            'vote_equiv', 'pass_at_k', 'script_match', 'truncated', 'generation_seconds']
    h.append('</table></div><h2>All metrics</h2><div class="wrap"><table><tr><th>Model</th><th>Mode</th><th>Status</th>'
             + ''.join(f'<th>{e(c)}</th>' for c in cols) + '</tr>')
    for r in report['results']:
        m = r.get('metrics', {})
        cells = [f'<td>{e(r["model"])}</td><td>{e(MODE_LABELS[r["mode"]])}</td><td>{e(r["status"])}'
                 + (f' <small>{e(r.get("reason", ""))}</small>' if r.get('reason') else '') + '</td>']
        cells += [f'<td class="num">{m[c]:.3f}</td>' if isinstance(m.get(c), (int, float)) else '<td>—</td>' for c in cols]
        h.append('<tr>' + ''.join(cells) + '</tr>')
    h.append('</table></div><h2>By script</h2><div class="wrap"><table><tr><th>Model</th><th>Mode</th><th>Script</th>'
             f'<th>n</th><th>{e(metric)}</th></tr>')
    for r in done:
        for s, m in r.get('script_metrics', {}).items():
            v = m.get(metric)
            h.append(f'<tr><td>{e(r["model"])}</td><td>{e(MODE_LABELS[r["mode"]])}</td><td>{e(s)}</td>'
                     f'<td class="num">{m.get(metric + "_n", 0)}</td><td class="num">{"—" if v is None else f"{v:.3f}"}</td></tr>')
    h.append('</table></div><h2>Sample predictions</h2>')
    for r in done:
        for p in r['predictions'][:2]:
            h.append(f'<details><summary>{e(r["model"])} / {e(MODE_LABELS[r["mode"]])} · {e(p["id"])} · '
                     f'{e(metric)} {p.get(metric, 0):.3f}</summary><p><b>Question</b></p><div class="md">{e(p["question"])}</div>'
                     f'<p><b>Prediction</b></p><div class="md">{e(p["answer"])}</div>'
                     f'<p><b>Reference</b></p><div class="md">{e(p["reference"])}</div></details>')
    h.append('<p><small>Final answers are compared by mathematical equivalence (numbers, fractions, units, sets and '
             'simple algebra) and arithmetic steps are checked where possible; proofs and explanations are not verified. '
             'Intervals are 95% bootstrap intervals over questions.</small></p>')
    # Formula typesetting: the same renderer as the web interface, embedded so the file works offline.
    katex, render = _asset('vendor/katex/katex.min.js'), _asset('render.js')
    if katex and render:
        h.append('<script>' + katex.replace('</script', '<\\/script') + '</script><script>' + render.replace('</script', '<\\/script')
                 + '</script><script>document.querySelectorAll(".md").forEach(el=>BNQA.renderAnswer(el, el.textContent))</script>')
    h.append('</html>')
    (folder / 'report.html').write_text(''.join(h), encoding='utf-8')


def train_all_summary(results):
    ok = [r for r in results if r['status'] == 'completed']
    notes = [f'{len(ok)} of {len(results)} models trained successfully.']
    for r in ok:
        a, b = r.get('initial_validation_loss'), r.get('final_validation_loss')
        if a and b:
            notes.append(f'{r["model"]}: validation loss {a:.3f} → {b:.3f} ({(a - b) / a * 100:+.1f}% improvement).')
    for r in results:
        if r['status'] != 'completed':
            notes.append(f'{r["model"]} {r["status"]}: {r.get("error") or "see its job log"}.')
    notes.append('Validation losses are not comparable across models with different tokenizers; '
                 'compare models with the held-out benchmark.')
    return notes


def execute(action, c, progress=print, demo=False, engine=None, stream=None, stop_event=None):
    """Run one job. stream(event) receives live answer text; stop_event ends generation on cancel."""
    validate(c)
    if action == 'index': return build_index(c['dataset'], c.get('method', 'bm25'))
    if action == 'chat':
        on_text = (lambda t: stream({'k': 0, 't': t})) if stream else None
        return infer(c, engine=engine, demo=demo, on_text=on_text, stop_event=stop_event)
    if action == 'compare': return compare(c, progress, engine=engine, demo=demo, stream=stream, stop_event=stop_event)
    if action == 'combine': return combine_reports(c.get('reports'))
    if demo: raise ValueError('Demo mode cannot train models or produce benchmark scores. Restart without --demo.')
    if action == 'train':
        from .train import train
        return train(c, new_id('run'), progress)
    if action == 'resume_train':
        from .train import train
        run = read_json(location('runs', c['run']) / 'manifest.json')
        return train(run['config'], c['run'], progress, resume=True)
    if action == 'resume_benchmark':
        return benchmark({}, progress, engine=engine, stop_event=stop_event, resume=c['report'])
    if action == 'train_all':
        # Command-line path: models one after another, each in its own process so memory is released.
        # (The server instead queues one train job per model, which runs them in parallel on several GPUs.)
        import subprocess, sys
        results = []
        models = c.get('models') or list(MODELS)
        for i, model in enumerate(models):
            progress(f'=== Training {model} ({i + 1}/{len(models)}) ===')
            ident = new_id('job')
            folder = location('jobs', ident)
            write_json(folder / 'request.json', dict(action='train', config=dict(c, model=model)))
            write_json(folder / 'manifest.json', {'id': ident, 'action': 'train', 'status': 'running',
                                                  'started': time.time(), 'parent': 'train_all', 'model': model})
            proc = subprocess.run([sys.executable, '-u', '-m', 'bnqa.cli', 'worker', ident], cwd=ROOT, check=False,
                                  stdout=sys.stderr)  # keep the parent's stdout clean JSON
            res = read_json(folder / 'result.json') if (folder / 'result.json').exists() else \
                {'error': f'Worker exited with code {proc.returncode} without a result (possibly out of memory).'}
            write_json(folder / 'manifest.json', {'id': ident, 'action': 'train', 'parent': 'train_all', 'model': model,
                                                  'status': 'completed' if proc.returncode == 0 else 'failed',
                                                  'exit_code': proc.returncode, 'finished': time.time()})
            results.append({'model': model, 'exit_code': proc.returncode, 'run': res.get('id'),
                            'status': res.get('status', 'failed'), 'error': res.get('error'),
                            'initial_validation_loss': res.get('initial_validation_loss'),
                            'final_validation_loss': res.get('final_validation_loss')})
        return {'models': results, 'takeaways': train_all_summary(results)}
    if action == 'benchmark': return benchmark(c, progress, engine=engine, stop_event=stop_event)
    raise ValueError('Unknown action')
