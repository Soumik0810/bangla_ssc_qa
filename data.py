"""Unicode-preserving import and source/duplicate connected-component splits."""
import csv
import hashlib
import io
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from .config import location, write_json, read_json
from . import schema
from .mathcheck import fallback_final, value_of, split_unit, strip_label, parts, normalize as math_normalize
from .mathtext import latex_to_plain

def normalize(s):
    return unicodedata.normalize('NFC', str(s or '')).replace('\r\n', '\n').strip()

def script_label(s):
    bn = bool(re.search('[\u0980-\u09ff]', s))
    en = bool(re.search('[A-Za-z]', s))
    return 'mixed_script' if bn and en else 'bangla_script' if bn else 'latin_or_other'

def load_rows(path, sheet=None):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == '.jsonl':
        return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if ext == '.json':
        obj = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(obj, dict):
            obj = obj.get('data', obj.get('rows', obj.get('Sheet1', obj)))
        if not isinstance(obj, list):
            raise ValueError('JSON must be a row array, or contain data/rows/Sheet1 as a row array.')
        return obj
    if ext in {'.csv', '.tsv', '.txt'}:
        return _read_delimited(path, '\t' if ext == '.tsv' else None)
    if ext == '.xlsx':
        import openpyxl
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = book[sheet] if sheet else book.active
        it = ws.iter_rows(values_only=True)
        headers = [str(x or '').strip() for x in next(it)]
        rows = [dict(zip(headers, row)) for row in it if any(v is not None for v in row)]
        book.close()
        return rows
    raise ValueError('Supported formats: XLSX, JSON, JSONL, CSV, TSV. Screenshots are not datasets.')

def _read_delimited(path, delimiter=None):
    raw = path.read_bytes()
    for enc in ('utf-8-sig', 'utf-16') if raw[:2] not in (b'\xff\xfe', b'\xfe\xff') else ('utf-16',):
        try:
            text = raw.decode(enc); break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('Text files must be UTF-8 or UTF-16 encoded.')
    if delimiter is None:  # comma, semicolon (European Excel), tab or pipe: most frequent in the header
        header = text.split('\n', 1)[0]
        counts = {d: header.count(d) for d in ',;\t|'}
        delimiter = max(counts, key=counts.get) if max(counts.values()) else ','
        if max(counts.values()) == 0:
            try:
                delimiter = csv.Sniffer().sniff(text[:20000], delimiters=',;\t|').delimiter
            except csv.Error:
                pass
    return list(csv.DictReader(io.StringIO(text, newline=''), delimiter=delimiter))


def derive_final(answer):
    """Final value stated unambiguously at the end of a reference solution, else ''."""
    value = fallback_final(answer)
    value = strip_label(math_normalize(value)) if value else ''
    if value and all(value_of(split_unit(p)[0]) is not None for p in parts(value)):
        return value
    return ''


def inspect(path, sheet=None, overrides=None, preview=5):
    """Detect the column mapping without importing; used by the interface before import."""
    flat, fmt = schema.flatten(load_rows(path, sheet))
    det = schema.detect(flat, overrides)
    aligned = schema.align(flat, det['mapping'])
    det.update(format=fmt, rows=len(flat), preview=[r for r in aligned[:preview] if isinstance(r, dict)])
    return det


def prepare(path, question=None, answer=None, group=None, sheet=None, seed=42, mapping=None,
            latex='keep', derive_finals=True):
    """Import any supported file. Columns are aligned to the sample.json fields automatically;
    `question`/`answer`/`group` or `mapping` ({role: column}) override the detection."""
    if latex not in {'keep', 'plain'}:
        raise ValueError('latex must be keep or plain')
    overrides = dict(mapping or {})
    for role, col in (('question', question), ('answer', answer), ('source', group)):
        if col:
            overrides[role] = col
    flat, fmt = schema.flatten(load_rows(path, sheet))
    det = schema.detect(flat, overrides)
    if not det['mapping']['question'] or not det['mapping']['answer']:
        raise ValueError('Could not find question and answer columns. Columns found: '
                         + ', '.join(map(str, det['columns'])) + '. Choose them manually.')
    raw = schema.align(flat, det['mapping'])
    fix = latex_to_plain if latex == 'plain' else (lambda x: x)
    rows, rejected, seen, duplicates, derived = [], [], set(), 0, 0
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            rejected.append({'row': i + 1, 'reason': 'not an object'}); continue
        q = normalize(fix(r.get('Question_OCR')))
        a = normalize(fix(r.get('Answer_OCR')))
        if not q or not a:
            rejected.append({'row': i + 1, 'reason': 'missing question or answer'}); continue
        pair = hashlib.sha256((q + '\0' + a).encode()).hexdigest()
        if pair in seen:
            duplicates += 1; continue
        seen.add(pair)
        source = normalize(r.get('source_id'))
        grouping = 'explicit'
        if not source:
            image_name = normalize(r.get('Question_Image'))
            # SSC_BAR_GM_2023_Q01.png -> SSC_BAR_GM_2023. Never fetch image links.
            match = re.search(r'([^/\\]+?)[_-]Q\d+', image_name, re.I)
            source = match.group(1) if match else 'question_' + hashlib.sha256(q.casefold().encode()).hexdigest()[:16]
            grouping = 'filename' if match else 'question_fallback'
        relevant = r.get('relevant_ids', [])
        if isinstance(relevant, str):
            relevant = [x.strip() for x in relevant.split(',') if x.strip()]
        if not isinstance(relevant, list):
            raise ValueError('relevant_ids must be a list or comma-separated IDs')
        final = normalize(fix(r.get('final_answer')))
        if not final and derive_finals and not det['mapping']['final_answer']:
            final = derive_final(a)
            derived += bool(final)
        rows.append({'id': normalize(r.get('id')) or pair[:20], 'question': q, 'answer': a,
                     'source_id': source, 'grouping': grouping, 'script': script_label(q + ' ' + a),
                     'question_image': normalize(r.get('Question_Image')),
                     'answer_image': normalize(r.get('Answer_Image')),
                     'final_answer': final, 'relevant_ids': relevant})
    if len(rows) < 10:
        raise ValueError('Need at least 10 valid unique QA rows for train/validation/test. Do not train from screenshots.')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate row IDs: provide unique IDs or omit the id column.')
    # Join both source groups and identical normalized questions, including conflicting answers.
    parent = list(range(len(rows)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    keys = {}
    for i, r in enumerate(rows):
        for key in [('s', r['source_id']), ('q', ' '.join(r['question'].casefold().split()))]:
            if key in keys:
                parent[find(i)] = find(keys[key])
            keys[key] = i
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(find(i), []).append(r)
    groups = list(groups.values())
    if len(groups) < 3:
        raise ValueError('Need at least 3 independent source groups. Add source_id per exam/book chapter. Never split one exam across sets just to bypass this check.')
    random.Random(seed).shuffle(groups)
    ntest = max(1, round(len(groups) * .1))
    nval = max(1, round(len(groups) * .1))
    partitions = {'test': groups[:ntest], 'validation': groups[ntest:ntest+nval], 'train': groups[ntest+nval:]}
    digest = hashlib.sha256(json.dumps({'rows': rows, 'seed': seed}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    ident = 'ds_' + digest[:16]
    target = location('datasets', ident)
    counts = {}
    for name, chunks in partitions.items():
        split = [row for chunk in chunks for row in chunk]
        counts[name] = len(split)
        write_json(target / (name + '.json'), split)
    conflicting = sum(1 for q, n in Counter(r['question'] for r in rows).items() if n > 1)
    warnings = ['Review OCR for minus signs, exponents, roots, fractions, sets and diagrams before training.']
    if any(r['grouping'] == 'question_fallback' for r in rows):
        warnings.append('Some groups use exact-question fallback. Add source_id to prevent paraphrase and exam leakage.')
    if derived:
        warnings.append(f'No final-answer column: final values were read from the last line of {derived} solutions '
                        '(labelled lines or "x = value" only). Check a few in the aligned file.')
    low = [r for r in ('question', 'answer') if det['confidence'][r] < .6]
    if low:
        warnings.append('Column detection was uncertain for ' + ' and '.join(low) + '. Check the mapping below.')
    if conflicting:
        warnings.append(f'{conflicting} repeated questions have differing answers. Review them; kept in the same split.')
    manifest = {'id': ident, 'name': Path(path).name, 'sha256': digest, 'seed': seed, 'counts': counts,
                'groups': len(groups), 'scripts': dict(Counter(r['script'] for r in rows)),
                'duplicate_pairs_removed': duplicates, 'rejected_rows': rejected, 'warnings': warnings,
                'column_mapping': {k: v for k, v in det['mapping'].items()},
                'mapping_confidence': det['confidence'], 'mapping_reasons': det['reasons'],
                'source_format': fmt, 'columns': det['columns'], 'latex': latex,
                'final_answers': {'column': sum(1 for r in rows if r['final_answer']) - derived, 'derived': derived,
                                  'missing': sum(1 for r in rows if not r['final_answer'])},
                'split_policy': 'source + exact-question connected components; 80/10/10 by group count'}
    # The whole accepted dataset in the sample.json field layout, for inspection or reuse.
    write_json(target / 'aligned.json', [{'id': r['id'], 'Question_OCR': r['question'], 'Answer_OCR': r['answer'],
                                          'source_id': r['source_id'], 'Question_Image': r['question_image'],
                                          'Answer_Image': r['answer_image'], 'final_answer': r['final_answer'],
                                          'relevant_ids': r['relevant_ids']} for r in rows])
    write_json(target / 'manifest.json', manifest)
    return manifest

def split_rows(dataset, split):
    if split not in {'train', 'validation', 'test'}: raise ValueError('Invalid split')
    return read_json(location('datasets', dataset) / (split + '.json'))
