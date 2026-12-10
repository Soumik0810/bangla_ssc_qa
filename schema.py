"""Automatic alignment of arbitrary question-answer files to the sample.json schema.

Any CSV/TSV/XLSX/JSON/JSONL layout is mapped onto the canonical fields
    id, Question_OCR, Answer_OCR, source_id, Question_Image, Answer_Image, final_answer, relevant_ids
in three steps:
  1. flatten  - chat formats (OpenAI `messages`, ShareGPT `conversations`), Alpaca
                (instruction/input/output) and nested objects become flat rows;
  2. detect   - each canonical role is matched to a column by header synonyms (English and
                Bangla) and, where headers are unhelpful, by content: question cues, text length,
                numeric short values, image file names, uniqueness;
  3. align    - rows are rewritten with canonical field names.
Every decision carries a confidence and a reason, so the interface can show and override it.
"""
import json
import re
import unicodedata

CANONICAL = ['id', 'Question_OCR', 'Answer_OCR', 'source_id', 'Question_Image', 'Answer_Image', 'final_answer', 'relevant_ids']
ROLE_FIELD = {'id': 'id', 'question': 'Question_OCR', 'answer': 'Answer_OCR', 'source': 'source_id',
              'question_image': 'Question_Image', 'answer_image': 'Answer_Image', 'final_answer': 'final_answer',
              'relevant_ids': 'relevant_ids'}
SYNONYMS = {
    'question': ['question_ocr', 'question', 'questions', 'question_text', 'prompt', 'problem', 'problem_text', 'query',
                 'instruction', 'q', 'ques', 'stem', 'input_text', 'প্রশ্ন', 'প্রশ্নসমূহ', 'সমস্যা', 'প্রশ্নের_লেখা'],
    'answer': ['answer_ocr', 'answer', 'answers', 'solution', 'solutions', 'response', 'output', 'completion', 'target',
               'explanation', 'rationale', 'worked_solution', 'answer_text', 'a', 'উত্তর', 'সমাধান', 'ব্যাখ্যা', 'উত্তরের_লেখা'],
    'source': ['source_id', 'source', 'exam', 'exam_name', 'board', 'paper', 'chapter', 'book', 'group', 'set', 'topic',
               'origin', 'subject', 'unit', 'উৎস', 'বোর্ড', 'অধ্যায়', 'পরীক্ষা', 'বই', 'বিষয়'],
    'id': ['id', 'uid', 'qid', 'question_id', 'item_id', 'row_id', 'idx', 'index', 'serial', 'sl', 'no', 'ক্রমিক', 'আইডি'],
    'final_answer': ['final_answer', 'final', 'result', 'short_answer', 'answer_key', 'key', 'gold', 'ground_truth',
                     'correct_answer', 'ans', 'label', 'numeric_answer', 'চূড়ান্ত_উত্তর', 'ফলাফল', 'সঠিক_উত্তর'],
    'question_image': ['question_image', 'image', 'question_img', 'img', 'image_path', 'image_file', 'figure', 'ছবি'],
    'answer_image': ['answer_image', 'answer_img', 'solution_image', 'solution_img'],
    'relevant_ids': ['relevant_ids', 'relevant', 'related_ids', 'supporting_ids', 'context_ids', 'references'],
}
QUESTION_CUES = re.compile(r'\?|？|কত|কী|কি\b|নির্ণয়|বের কর|প্রমাণ|সমাধান কর|find|solve|what|how|calculate|evaluate|'
                           r'prove|show that|determine|simplify|which|যদি|if\b', re.I)
IMAGE = re.compile(r'\.(png|jpe?g|gif|webp|bmp|tiff?)$', re.I)
ROLE_ORDER = ['question', 'answer', 'final_answer', 'source', 'id', 'question_image', 'answer_image', 'relevant_ids']


def key(name):
    """Normalise a header for matching: 'Question (OCR)' -> 'question_ocr'."""
    s = unicodedata.normalize('NFC', str(name)).casefold().strip()
    s = re.sub(r'[\s\-./()\[\]:]+', '_', s).strip('_')
    return s.split('.')[-1] if s else s


def text(v):
    if v is None:
        return ''
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    if isinstance(v, list):
        return '\n'.join(text(x) for x in v if text(x))
    if isinstance(v, dict):
        for k in ('text', 'value', 'content', 'answer'):
            if k in v:
                return text(v[k])
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _flat(obj, prefix=''):
    out = {}
    for k, v in obj.items():
        name = f'{prefix}{k}'
        if isinstance(v, dict) and not any(x in v for x in ('text', 'value', 'content')):
            out.update(_flat(v, name + '.'))
        else:
            out[name] = v
    return out


def _chat_pairs(turns, role_key, text_key, user_roles, bot_roles):
    pairs, pending = [], None
    for t in turns:
        if not isinstance(t, dict):
            continue
        role = str(t.get(role_key, '')).lower()
        if role in user_roles:
            pending = text(t.get(text_key))
        elif role in bot_roles and pending is not None:
            pairs.append((pending, text(t.get(text_key)))); pending = None
    return pairs


def flatten(raw):
    """Turn raw records into flat dicts. Returns (rows, format_name)."""
    rows, formats = [], set()
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            rows.append(r); continue
        extra = {k: v for k, v in r.items() if k not in ('messages', 'conversations')}
        if isinstance(r.get('messages'), list):
            formats.add('chat_messages')
            pairs = _chat_pairs(r['messages'], 'role', 'content', {'user', 'human'}, {'assistant', 'model', 'gpt'})
        elif isinstance(r.get('conversations'), list):
            formats.add('sharegpt')
            pairs = _chat_pairs(r['conversations'], 'from', 'value', {'human', 'user'}, {'gpt', 'assistant', 'model'})
        else:
            pairs = None
        if pairs is not None:
            for j, (q, a) in enumerate(pairs):
                row = _flat(extra); row.update(question=q, answer=a)
                if len(pairs) > 1 and 'id' in row:
                    row['id'] = f'{text(row["id"])}_{j + 1}'
                rows.append(row)
            continue
        flat = _flat(r)
        keys = {key(k): k for k in flat}
        if 'instruction' in keys and 'output' in keys:  # Alpaca: instruction (+ input) -> question
            formats.add('alpaca')
            inp = text(flat.get(keys.get('input', ''), ''))
            flat['question'] = text(flat.pop(keys['instruction'])) + (('\n\n' + inp) if inp.strip() else '')
            flat['answer'] = flat.pop(keys['output'])
            flat.pop(keys.get('input', ''), None)
        rows.append(flat)
    return rows, (sorted(formats)[0] if len(formats) == 1 else 'mixed' if formats else 'table')


def column_stats(rows, columns, limit=500):
    stats = {}
    sample = [r for r in rows[:limit] if isinstance(r, dict)]
    for c in columns:
        vals = [text(r.get(c)).strip() for r in sample]
        filled = [v for v in vals if v]
        n = max(1, len(filled))
        stats[c] = {
            'fill': len(filled) / max(1, len(vals)),
            'mean_len': sum(len(v) for v in filled) / n,
            'question_cues': sum(bool(QUESTION_CUES.search(v)) for v in filled) / n,
            'numeric_short': sum(len(v) <= 24 and bool(re.search(r'[\d০-৯]', v)) for v in filled) / n,
            'images': sum(bool(IMAGE.search(v)) for v in filled) / n,
            'unique': len(set(filled)) / n,
            'multiline': sum('\n' in v for v in filled) / n,
        }
    return stats


def _name_score(role, col):
    k = key(col)
    syns = SYNONYMS[role]
    if k in syns:
        return 1.0 - syns.index(k) * 0.004, f'header "{col}" is a known name for this field'
    parts = set(k.split('_'))
    for s in syns:
        if len(s) > 2 and (s in parts or (len(s) > 4 and s in k)):
            return 0.75, f'header "{col}" contains "{s}"'
    return 0., ''


def _short_numeric(st):
    return st['numeric_short'] > .8 and st['mean_len'] <= 24


def _contained(rows, col, answer_col, limit=300):
    hits = n = 0
    for r in rows[:limit]:
        if not isinstance(r, dict):
            continue
        v, a = text(r.get(col)).strip(), text(r.get(answer_col))
        if v:
            n += 1; hits += v in a
    return hits / n if n else 0.


def detect(rows, overrides=None):
    """Choose a column for each canonical role. `overrides` maps role -> column (or '' to force none)."""
    columns = []
    for r in rows:
        if isinstance(r, dict):
            for c in r:
                if c not in columns:
                    columns.append(c)
    stats = column_stats(rows, columns)
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    mapping, conf, reasons, used = {}, {}, {}, set()
    for role, col in overrides.items():
        if role not in SYNONYMS:
            raise ValueError(f'Unknown field role: {role}')
        if col and col not in columns:
            raise ValueError(f'Column "{col}" not found. Available: {", ".join(map(str, columns))}')
        mapping[role], conf[role], reasons[role] = (col or None), 1.0, 'chosen by you'
        if col:
            used.add(col)
    # 1) header names
    candidates = sorted(((_name_score(role, c), role, c) for role in ROLE_ORDER for c in columns
                         if role not in mapping), key=lambda x: -x[0][0])
    for (score, why), role, c in candidates:
        if score <= 0 or role in mapping or c in used:
            continue
        st = stats[c]
        if role == 'question' and st['mean_len'] < 2:
            continue
        if role == 'final_answer' and st['mean_len'] > 60:
            continue  # a long "answer" column is a solution, not a final value
        mapping[role], conf[role], reasons[role] = c, round(score, 2), why
        used.add(c)
    # A short numeric "answer" next to a longer solution column: solution -> answer, short -> final.
    a = mapping.get('answer')
    if a and 'final_answer' not in mapping and _short_numeric(stats[a]) and 'answer' not in overrides:
        longer = [c for c in columns if c not in used and stats[c]['mean_len'] > max(12, 2 * stats[a]['mean_len'])
                  and (_name_score('answer', c)[0] > 0 or stats[c]['multiline'] > .2)]
        if longer:
            mapping['final_answer'], conf['final_answer'] = a, .8
            reasons['final_answer'] = f'"{a}" holds short values while "{longer[0]}" holds full solutions'
            mapping['answer'], conf['answer'] = longer[0], .8
            reasons['answer'] = f'"{longer[0]}" holds the full worked solutions'
            used.add(longer[0])
    # 2) content for question/answer when headers did not decide
    free = [c for c in columns if c not in used and stats[c]['fill'] > .5 and stats[c]['images'] < .5]
    if 'question' not in mapping and free:
        c = max(free, key=lambda c: (stats[c]['question_cues'], stats[c]['unique'], -abs(stats[c]['mean_len'] - 120)))
        if stats[c]['mean_len'] >= 5:
            mapping['question'], conf['question'] = c, round(.4 + .5 * stats[c]['question_cues'], 2)
            reasons['question'] = f'"{c}" reads like questions ({stats[c]["question_cues"]:.0%} contain question cues)'
            used.add(c); free.remove(c)
    if 'answer' not in mapping and free:
        c = max(free, key=lambda c: (stats[c]['mean_len'] * (1 + stats[c]['multiline'])))
        if stats[c]['mean_len'] >= 2:
            mapping['answer'], conf['answer'] = c, .5
            reasons['answer'] = f'"{c}" is the longest remaining text column (average {stats[c]["mean_len"]:.0f} characters)'
            used.add(c); free.remove(c)
    # 3) content for optional roles
    if 'final_answer' not in mapping:
        ans = mapping.get('answer')
        for c in [c for c in free if _short_numeric(stats[c]) and key(c) not in SYNONYMS['id']]:
            share = _contained(rows, c, ans) if ans else 0.
            if share >= .6:
                mapping['final_answer'], conf['final_answer'] = c, round(.5 + .4 * share, 2)
                reasons['final_answer'] = f'"{c}" holds short values that appear in {share:.0%} of the solutions'
                used.add(c); free.remove(c)
                break
    if 'question_image' not in mapping:
        imgs = [c for c in columns if c not in used and stats[c]['images'] > .5]
        if imgs:
            mapping['question_image'], conf['question_image'] = imgs[0], .6
            reasons['question_image'] = f'"{imgs[0]}" contains image file names'
    for role in ROLE_ORDER:
        mapping.setdefault(role, None)
        conf.setdefault(role, 0.)
        reasons.setdefault(role, 'no matching column')
    return {'mapping': mapping, 'confidence': conf, 'reasons': reasons, 'columns': columns,
            'stats': {c: {k: round(v, 3) for k, v in s.items()} for c, s in stats.items()}}


def align(rows, mapping):
    """Rewrite rows with canonical field names. Non-dict rows are kept for rejection reporting."""
    out = []
    for r in rows:
        if not isinstance(r, dict):
            out.append(r); continue
        new = {}
        for role, field in ROLE_FIELD.items():
            col = mapping.get(role)
            v = r.get(col) if col else None
            new[field] = v if role == 'relevant_ids' and isinstance(v, list) else text(v)
        out.append(new)
    return out
