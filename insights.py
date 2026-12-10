"""Key takeaways computed from measurements.

Every statement here is derived from numbers the application actually recorded. Nothing is a
fixed claim about model quality. Thresholds are heuristics and are stated in the text.
"""
import math
import re
from collections import Counter

from .config import MODE_LABELS
from .mathcheck import check_steps, question_satisfied
PRIMARY_NAMES = {'final_answer_equiv': 'final-answer accuracy (mathematical equivalence)',
                 'final_answer_exact': 'final-answer accuracy (exact)', 'token_f1': 'token F1'}

BN = re.compile('[\u0980-\u09ff]')
LATIN = re.compile('[A-Za-z]')
FINAL = re.compile(r'<final>(.*?)</final>', re.S)
CITE = re.compile(r'\[S(\d+)\]')


def script_share(text):
    """Fraction of letters that are Bengali script (0..1), or None when there are no letters."""
    bn, la = len(BN.findall(text or '')), len(LATIN.findall(text or ''))
    return None if bn + la == 0 else bn / (bn + la)


def script_matches(question, answer):
    """True when the answer uses Bengali letters for a Bengali-dominant question and vice versa.

    Mixed Bangla/English is normal in this domain, so we only flag answers whose dominant
    script flips (e.g. a mostly-Bangla question answered with no Bangla at all)."""
    q, a = script_share(question), script_share(answer)
    if q is None or a is None:
        return None
    if q >= .5:
        return a >= .2
    return a <= .8


def final_answer(text):
    m = FINAL.search(text or '')
    return m.group(1).strip() if m else None


def _ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def copy_ratio(answer, sources, n=6):
    """Share of the answer's word 6-grams that also occur in the retrieved text."""
    words = (answer or '').split()
    grams = _ngrams(words, n)
    if not grams or not sources:
        return 0.
    pool = set()
    for s in sources:
        pool |= _ngrams(s.get('text', '').split(), n)
    return len(grams & pool) / len(grams)


def pct(x):
    return f'{100 * x:.0f}%'


def label(model, mode):
    return f'{model} / {MODE_LABELS.get(mode, mode)}'


# ---------------------------------------------------------------- training

def tokenization_profile(tokenizer, rows, limit=400):
    """Measure how expensive each script is for this tokenizer on the user's own rows."""
    per, lengths = {}, []
    for r in rows[:limit]:
        text = r['question'] + '\n' + r['answer']
        n = len(tokenizer(text, add_special_tokens=False)['input_ids'])
        lengths.append(n)
        bucket = per.setdefault(r.get('script', 'unknown'), [0, 0])
        bucket[0] += len(text)
        bucket[1] += n
    lengths.sort()

    def q(p):
        return lengths[min(len(lengths) - 1, int(p * (len(lengths) - 1) + .5))] if lengths else 0
    return {'rows_measured': len(lengths), 'tokens_p50': q(.5), 'tokens_p95': q(.95), 'tokens_max': q(1.),
            'chars_per_token': {k: round(c / max(t, 1), 2) for k, (c, t) in per.items()}}


def training_takeaways(m, curve):
    out = []
    init, final = m.get('initial_validation_loss'), m.get('final_validation_loss')
    if init is not None and final is not None and math.isfinite(init) and math.isfinite(final):
        change = (init - final) / init if init else 0
        ppl = f' (perplexity {math.exp(init):.1f} → {math.exp(final):.1f})' if init < 7 else ''
        if change > .01:
            out.append(f'Validation loss fell {pct(change)} from {init:.3f} to {final:.3f}{ppl}. '
                       'The adapter is learning the answer style of your data.')
        elif change < -.01:
            out.append(f'Validation loss rose {pct(-change)} ({init:.3f} → {final:.3f}). '
                       'Fine-tuning made held-out answers less likely; lower the learning rate or epochs.')
        else:
            out.append(f'Validation loss barely changed ({init:.3f} → {final:.3f}). Try more epochs, a higher '
                       'learning rate, a larger LoRA rank or all-linear LoRA targets.')
    evals = [(r.get('epoch'), r['eval_loss'], r.get('step')) for r in curve if isinstance(r.get('eval_loss'), (int, float))]
    # The first and last evaluations are the explicit before/after passes; epoch evaluations sit between.
    epochs = evals[1:-1] if len(evals) > 2 else []
    if len(epochs) >= 2:
        best_i = min(range(len(epochs)), key=lambda i: epochs[i][1])
        if best_i < len(epochs) - 1 and epochs[-1][1] > epochs[best_i][1] * 1.02:
            ep, loss, step = epochs[best_i]
            out.append(f'Overfitting signal: validation loss was lowest at epoch {ep:.2g} (step {step}, {loss:.3f}) '
                       f'and rose to {epochs[-1][1]:.3f} by the end. The saved adapter is that best checkpoint; '
                       'future runs can use fewer epochs.')
    train_losses = [r['loss'] for r in curve if isinstance(r.get('loss'), (int, float))]
    if train_losses and final is not None:
        tail = train_losses[-max(1, len(train_losses) // 5):]
        gap = final - sum(tail) / len(tail)
        if gap > .5:
            out.append(f'Generalisation gap: recent training loss is {gap:.2f} lower than validation loss. '
                       'The model fits training rows much better than unseen sources; more data or '
                       'regularisation will help more than more epochs.')
    tok = m.get('tokenization', {})
    used, skipped = tok.get('train_used', 0), len(tok.get('train_skipped_ids', []))
    if skipped:
        prof = tok.get('profile', {})
        out.append(f'{skipped} of {used + skipped} training rows ({pct(skipped / (used + skipped))}) exceeded the '
                   f'{m["config"].get("max_length", 1024)}-token limit and were excluded. 95th-percentile row '
                   f'length is {prof.get("tokens_p95", "?")} tokens; raise the sequence length if memory allows.')
    cpt = tok.get('profile', {}).get('chars_per_token', {})
    names = {'bangla_script': 'Bangla-script', 'mixed_script': 'mixed Bangla/English', 'latin_or_other': 'Latin-script'}
    latin = cpt.get('latin_or_other')
    for k in ['bangla_script', 'mixed_script']:
        if cpt.get(k) and latin:
            out.append(f'Tokenizer cost: {names[k]} rows average {cpt[k]} characters per token versus {latin} for '
                       f'Latin-script rows, so they need about {latin / cpt[k]:.1f}× more tokens for the same text length. '
                       'Budget sequence length, context and output limits accordingly.')
        elif cpt.get(k):
            out.append(f'Tokenizer cost: {names[k]} rows average {cpt[k]} characters per token.')
    if used and used < 200:
        out.append(f'Only {used} training rows were used. Expect modest, high-variance gains; '
                   'judge the adapter on the held-out comparison, not on loss alone.')
    tp, total = m.get('trainable_parameters'), m.get('total_parameters')
    if tp and total:
        out.append(f'LoRA trained {tp:,} parameters ({100 * tp / total:.2f}% of {total:,}); the base weights are unchanged.')
    dur = m.get('duration_seconds')
    if dur:
        extra = f', peak GPU memory {m["peak_gpu_gib"]:.1f} GiB' if m.get('peak_gpu_gib') else ''
        out.append(f'Training took {dur / 60:.1f} minutes{extra}.')
    out.append('Loss measures likelihood of reference answers, not mathematical correctness. '
               'Run the held-out comparison before concluding the adapter answers better.')
    return out


# ---------------------------------------------------------------- inference

def inference_takeaways(out, question, mode, dropped_sources=0):
    notes = []
    answer = out.get('answer', '')
    if not answer.strip():
        notes.append('The model produced no visible text. Check the output-token limit and the prompt.')
    match = script_matches(question, answer)
    if match is False:
        qs = script_share(question)
        notes.append(f'Language drift: the question is {pct(qs)} Bengali script but the answer is '
                     f'{pct(script_share(answer) or 0)} Bengali script.')
    elif match:
        notes.append('The answer keeps the question\'s dominant script.')
    fa = final_answer(answer)
    notes.append(f'Final answer tag: {fa}.' if fa else 'No <final> tag was produced; scoring falls back to a clearly '
                 'labelled last line such as "x = 3", if there is one.')
    steps = check_steps(answer, fa)
    if steps['steps_checked']:
        if steps['steps_ok'] == steps['steps_checked']:
            notes.append(f'All {steps["steps_checked"]} checkable arithmetic step(s) are correct.')
        else:
            notes.append(f'{steps["steps_checked"] - steps["steps_ok"]} of {steps["steps_checked"]} checkable step(s) do not '
                         f'hold, first: "{steps["first_error"]}".')
    if fa and question:
        sat = question_satisfied(question, fa)
        if sat is not None:
            notes.append('Substituting the final answer into the question\'s equation: it ' +
                         ('satisfies it.' if sat else 'does NOT satisfy it.'))
    sources = out.get('sources') or []
    if mode.startswith('rag'):
        if not sources:
            notes.append('RAG mode ran without evidence: nothing was retrieved or nothing fit in the context window.')
        else:
            cited = sorted({int(x) for x in CITE.findall(answer) if 0 < int(x) <= len(sources)})
            if cited:
                notes.append('Cited retrieved passages: ' + ', '.join(f'[S{i}]' for i in cited) + '. Check they are relevant.')
            else:
                notes.append(f'{len(sources)} passages were supplied but none were cited.')
            cr = copy_ratio(answer, sources)
            if cr > .5:
                notes.append(f'{pct(cr)} of the answer\'s 6-word phrases appear verbatim in retrieved text. '
                             'It may be copying a similar solved problem; verify the numbers match this question.')
        if dropped_sources:
            notes.append(f'{dropped_sources} retrieved passage(s) were dropped to fit the context limit.')
    if out.get('hit_output_limit'):
        notes.append('Output hit the token limit; the solution may be cut off.')
    if out.get('cold_load'):
        notes.append(f'Model loaded in {out.get("load_seconds", 0):.1f} s; the next question with this model and mode family reuses it.')
    if out.get('tokens_per_second'):
        notes.append(f'Generated {out.get("output_tokens", 0)} tokens at {out["tokens_per_second"]:.1f} tokens/s.')
    return notes


def compare_takeaways(results, question):
    ok = [r for r in results if r.get('status') == 'completed']
    notes = []
    if not ok:
        return ['No combination completed. Check adapters, index selection and the job log.']
    finals = Counter(f for f in (final_answer(r['answer']) for r in ok) if f)
    if finals:
        top, n = finals.most_common(1)[0]
        notes.append(f'{n} of {len(ok)} answers give final answer "{top}"' +
                     (f'; {len(finals) - 1} other value(s) also appear.' if len(finals) > 1 else '.') +
                     ' Agreement is not proof; check the steps.')
    else:
        notes.append('No combination produced a <final> tag, so answers cannot be compared on a final value.')
    fast = min(ok, key=lambda r: r.get('generation_seconds', 1e9))
    notes.append(f'Fastest generation: {label(fast["model"], fast["mode"])} ({fast.get("generation_seconds", 0):.2f} s).')
    drift = [label(r['model'], r['mode']) for r in ok if script_matches(question, r['answer']) is False]
    if drift:
        notes.append('Language drift in: ' + ', '.join(drift) + '.')
    trunc = [label(r['model'], r['mode']) for r in ok if r.get('hit_output_limit')]
    if trunc:
        notes.append('Hit the output limit: ' + ', '.join(trunc) + '.')
    failed = [r for r in results if r.get('status') != 'completed']
    if failed:
        notes.append(f'{len(failed)} combination(s) skipped or failed: ' +
                     '; '.join(f'{label(r["model"], r["mode"])} ({r.get("reason", r.get("status"))})' for r in failed) + '.')
    notes.append('A single question is an anecdote. Use the held-out comparison for conclusions.')
    return notes


# ---------------------------------------------------------------- benchmark

def _paired(a_preds, b_preds, field='token_f1', eps=1e-9):
    a = {p['id']: p.get(field) for p in a_preds}
    better = worse = tie = 0
    for p in b_preds:
        x, y = a.get(p['id']), p.get(field)
        if x is None or y is None:
            continue
        if y > x + eps:
            better += 1
        elif y < x - eps:
            worse += 1
        else:
            tie += 1
    return better, worse, tie


def benchmark_takeaways(report):
    done = [r for r in report['results'] if r['status'] == 'completed']
    n = len(report.get('test_ids', []))
    out = []
    if not done:
        return ['No combination completed. Inspect skipped and failed reasons.']
    primary = next((m for m in ('final_answer_equiv', 'final_answer_exact') if all(m in r['metrics'] for r in done)), 'token_f1')
    pname = PRIMARY_NAMES[primary]
    ranked = sorted(done, key=lambda r: -r['metrics'].get(primary, 0))
    top = ranked[0]['metrics'].get(primary, 0)
    leaders = [r for r in ranked if abs(r['metrics'].get(primary, 0) - top) < 1e-9]
    if top <= 0:
        out.append(f'Every completed combination scored 0 on {pname}. There is no winner; inspect predictions, '
                   'prompt format and output limits.')
    elif len(leaders) > 1:
        out.append(f'Tie for best {pname} ({top:.3f}): ' + ', '.join(label(r['model'], r['mode']) for r in leaders) + '.')
    else:
        runner = ranked[1]['metrics'].get(primary, 0) if len(ranked) > 1 else None
        margin = f', ahead of {label(ranked[1]["model"], ranked[1]["mode"])} by {top - runner:.3f}' if runner is not None else ''
        out.append(f'Best {pname}: {label(leaders[0]["model"], leaders[0]["mode"])} at {top:.3f}{margin} (n={n}).')
    if n < 30:
        out.append(f'Only {n} held-out questions. Differences under about 0.05 are likely noise at this size.')

    by_model = {}
    for r in done:
        by_model.setdefault(r['model'], {})[r['mode']] = r
    for model, modes in by_model.items():
        vals = {m: r['metrics'].get(primary, 0) for m, r in modes.items()}
        hi = max(vals.values())
        tops = [m for m, v in vals.items() if abs(v - hi) < 1e-9]
        if len(modes) > 1 and len(tops) == len(modes):
            out.append(f'{model}: all {len(modes)} modes tied at {hi:.3f} {pname}.')
        elif len(modes) > 1:
            out.append(f'{model}: best mode is ' + ' = '.join(MODE_LABELS[m] for m in tops) + f' ({hi:.3f} {pname}).')

    groups = {}
    for cmp in report.get('comparisons', []):
        groups.setdefault((cmp['from'], cmp['to'], cmp['what']), []).append(cmp)
    for (a, b, what), items in groups.items():
        mean = sum(c['mean_diff'] or 0 for c in items) / len(items)
        clear = [c for c in items if c['lo'] is not None and (c['lo'] > 0 or c['hi'] < 0)]
        wins = [sum(c[k] for c in items) for k in ('better', 'worse', 'tied')]
        text = (f'{what} vs {MODE_LABELS[a]}: mean {pname} change {mean:+.3f} across {len(items)} model(s); '
                f'question-level {wins[0]} better, {wins[1]} worse, {wins[2]} tied. ')
        if clear:
            text += ('95% interval excludes zero for ' + ', '.join(
                f'{c["model"]} ({c["mean_diff"]:+.3f}, {c["lo"]:+.3f} to {c["hi"]:+.3f})' for c in clear) + '.')
        else:
            text += 'No model shows a change larger than the noise (every 95% interval includes zero).'
        out.append(text)

    scripts = sorted({s for r in done for s in r.get('script_metrics', {})})
    for s in scripts:
        cands = [(r, r['script_metrics'][s]) for r in done if s in r.get('script_metrics', {})]
        if cands:
            r, m = max(cands, key=lambda x: x[1].get(primary, 0))
            ties = sum(abs(x[1].get(primary, 0) - m.get(primary, 0)) < 1e-9 for x in cands)
            who = f'{ties} combinations tie' if ties > 1 else f'best is {label(r["model"], r["mode"])}'
            out.append(f'{s.replace("_", " ").capitalize()} questions (n={m["n"]}): {who} at {m.get(primary, 0):.3f}.')

    if top > 0:
        fast = [r for r in done if r['metrics'].get(primary, 0) >= top - .02]
        if fast:
            quick = min(fast, key=lambda r: r['metrics'].get('generation_seconds', 1e9))
            leader_t = leaders[0]['metrics'].get('generation_seconds')
            qt = quick['metrics'].get('generation_seconds')
            if quick is not leaders[0] and leader_t and qt and qt < leader_t * .8:
                out.append(f'Speed/quality: {label(quick["model"], quick["mode"])} is within 0.02 of the best score '
                           f'and {leader_t / qt:.1f}× faster per answer ({qt:.2f} s vs {leader_t:.2f} s).')
    drift = [(r, r['metrics'].get('script_match')) for r in done if r['metrics'].get('script_match') is not None]
    bad = [label(r['model'], r['mode']) + f' ({pct(v)})' for r, v in drift if v < .8]
    if bad:
        out.append('Language fidelity below 80% (answers keeping the question\'s script): ' + ', '.join(bad) + '.')
    trunc = [label(r['model'], r['mode']) + f' ({pct(r["metrics"]["truncated"])})' for r in done
             if r['metrics'].get('truncated', 0) > .2]
    if trunc and len(trunc) == len(done) and len(done) > 3:
        out.append(f'All {len(done)} combinations hit the output limit on more than 20% of answers. '
                   'Raise output tokens before drawing any conclusion.')
    elif trunc:
        out.append('More than 20% of answers hit the output limit in: ' + ', '.join(trunc) +
                   '. Raise output tokens before comparing these.')
    rec = [r['metrics'] for r in done if 'retrieval_recall' in r['metrics']]
    if rec:
        out.append(f'Retrieval recall@k averaged {sum(m["retrieval_recall"] for m in rec) / len(rec):.2f} '
                   'on rows with labelled relevant_ids.')
    skipped = [r for r in report['results'] if r['status'] != 'completed']
    if skipped:
        out.append(f'{len(skipped)} combination(s) not scored: ' + '; '.join(
            f'{label(r["model"], r["mode"])} — {r.get("reason", r["status"])}' for r in skipped[:8]) +
            ('…' if len(skipped) > 8 else '') + '.')
    samples = report.get('samples', 1)
    out.append('Final answers are checked by mathematical equivalence and arithmetic steps where possible; explanations '
               'and proofs are not verified. ' + (
                   f'{samples} sampled answers per question; intervals cover question-to-question variation. '
                   if samples > 1 else 'One greedy answer per question; intervals cover question-to-question variation only. ') +
               'Before publishing a ranking, repeat on differently seeded splits and use Combine reports.')
    return out


def combined_takeaways(combined):
    """Takeaways across several reports (for example datasets split with different seeds)."""
    rows, metric = combined['rows'], PRIMARY_NAMES.get(combined['metric'], combined['metric'])
    if not rows:
        return ['No combination completed in all selected reports.']
    n = len(combined['reports'])
    best = max(rows, key=lambda r: r['mean'])
    out = [f'Across {n} reports, best mean {metric}: {label(best["model"], best["mode"])} at {best["mean"]:.3f} '
           f'(SD {best["sd"]:.3f} over {best["n"]} report(s)).']
    close = [r for r in rows if r is not best and r['mean'] >= best['mean'] - best['sd']]
    if close:
        out.append('Within one standard deviation of the best: ' + ', '.join(label(r['model'], r['mode']) for r in close) + '.')
    unstable = [r for r in rows if r['sd'] > .1]
    if unstable:
        out.append('Large variation between reports (SD above 0.1) for ' + ', '.join(label(r['model'], r['mode']) for r in unstable)
                   + '; results depend on which questions are in the test split.')
    seeds = {r.get('dataset_seed') for r in combined['reports']}
    if len(seeds) < n:
        out.append('Some reports share a split seed; for split-to-split variation, import the data with different seeds.')
    return out
