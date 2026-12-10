import re
from collections import Counter
from .data import normalize
from .retrieval import tokens
from .insights import script_matches
from .mathtext import latex_to_plain
from .mathcheck import equivalent, extract_final, fallback_final, check_steps, question_satisfied

METRICS_VERSION = 2


def f1(a, b):
    if not a and not b:
        return 1.
    if not a or not b:
        return 0.
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b))


def _norm(x):
    x = re.sub(r'\[S\d+\]|</?final>', ' ', x or '')
    return ' '.join(normalize(latex_to_plain(x)).casefold().split())


def final_of(prediction):
    """(final answer text, came_from_tag). Tagged answers win; otherwise a strict fallback."""
    tagged = extract_final(prediction)
    return (tagged, True) if tagged else (fallback_final(prediction), False)


def scores(prediction, reference, final_answer='', question=''):
    p, r = _norm(prediction), _norm(reference)
    out = {'exact_match': float(p == r), 'token_f1': f1(tokens(p), tokens(r)),
           'character_f1': f1(list(p.replace(' ', '')), list(r.replace(' ', ''))), 'answer_chars': len(p)}
    if question:
        match = script_matches(question, prediction)
        if match is not None:
            out['script_match'] = float(match)
    pred_final, tagged = final_of(prediction)
    out['final_tag_rate'] = float(tagged)
    if final_answer:
        # Legacy strict metric: tagged and string-equal after normalisation.
        out['final_answer_exact'] = float(tagged and _norm(pred_final) == _norm(final_answer))
        eq = equivalent(pred_final, final_answer) if pred_final else {'equal': False, 'method': 'missing', 'unit': None}
        equal = eq['equal'] if eq['equal'] is not None else _norm(pred_final) == _norm(final_answer)
        out['final_answer_equiv'] = float(bool(equal))
        out['final_match_method'] = eq['method']
        if eq['unit'] is not None:
            out['unit_ok'] = float(eq['unit'] == 'ok')
    steps = check_steps(prediction, pred_final)
    if steps['steps_checked']:
        out['steps_checked'] = steps['steps_checked']
        out['step_accuracy'] = steps['steps_ok'] / steps['steps_checked']
        out['first_step_error'] = steps['first_error']
    if question and pred_final:
        sat = question_satisfied(question, pred_final)
        if sat is not None:
            out['question_satisfied'] = float(sat)
    return out


FIELDS = ['exact_match', 'token_f1', 'character_f1', 'final_answer_exact', 'final_answer_equiv', 'unit_ok',
          'final_tag_rate', 'step_accuracy', 'steps_checked', 'question_satisfied', 'script_match',
          'vote_equiv', 'pass_at_k', 'sample_agreement', 'answer_chars', 'input_tokens', 'output_tokens',
          'generation_seconds', 'total_seconds', 'tokens_per_second', 'peak_gpu_gib', 'truncated',
          'retrieval_recall', 'retrieval_mrr']


def aggregate(rows):
    out = {'n': len(rows)}
    for k in FIELDS:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float, bool)) and r.get(k) is not None]
        if vals:
            out[k] = sum(vals) / len(vals); out[k + '_n'] = len(vals)
    return out
