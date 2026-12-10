"""Mathematical answer checking without eval.

A small recursive-descent parser evaluates arithmetic with exact fractions where possible.
On top of it:
  equivalent(pred, ref)   numeric / symbolic / set / unit-aware equality of final answers
  check_steps(answer)     verifies arithmetic steps "a = b" and consistency with the final value
  question_satisfied(q,v) substitutes the predicted value into the question's equation(s)
Expressions are limited in length, depth and exponent size, so hostile input cannot hang or
exhaust memory. Anything that cannot be parsed returns None ("undecidable"), never an error.
"""
import math
import random
import re
import unicodedata
from fractions import Fraction
from .mathtext import latex_to_plain

MAX_LEN = 240
BN_DIGITS = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')
SUPER = {'⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', '⁻': '-'}
FUNCS = {'sqrt', 'sin', 'cos', 'tan', 'log', 'ln', 'abs'}
CONSTS = {'pi': math.pi}
FINAL = re.compile(r'<final>(.*?)</final>', re.S | re.I)
LABEL = re.compile(r'^\s*(?:final\s+answer|answer|ans|result|উত্তর|নির্ণেয়\s*মান|সমাধান|সুতরাং|অতএব|therefore|hence|so|তাই|∴)'
                   r'\s*[:：=\-–]?\s*', re.I)
UNITS = {}
for names, dim, factor in [
    ('mm মিমি মিলিমিটার', 'length', 1e-3), ('cm সেমি সেন্টিমিটার', 'length', 1e-2), ('m মি মিটার', 'length', 1.),
    ('km কিমি কিলোমিটার', 'length', 1e3), ('in inch inches ইঞ্চি', 'length', .0254), ('ft feet foot ফুট', 'length', .3048),
    ('cm² cm^2 বর্গসেমি বর্গ_সেমি বর্গ_সেন্টিমিটার', 'area', 1e-4), ('m² m^2 বর্গমিটার বর্গ_মিটার', 'area', 1.),
    ('km² km^2 বর্গকিমি বর্গ_কিলোমিটার', 'area', 1e6), ('হেক্টর hectare', 'area', 1e4), ('একর acre', 'area', 4046.8564224),
    ('cm³ cm^3 ঘনসেমি ঘন_সেমি cc', 'volume', 1e-6), ('m³ m^3 ঘনমিটার ঘন_মিটার', 'volume', 1.),
    ('l L liter litre লিটার', 'volume', 1e-3), ('ml mL মিলি মিলিলিটার', 'volume', 1e-6),
    ('mg মিলিগ্রাম', 'mass', 1e-6), ('g gm gram grams গ্রাম', 'mass', 1e-3), ('kg কেজি কিলোগ্রাম', 'mass', 1.),
    ('কুইন্টাল quintal', 'mass', 100.), ('ton tonne টন', 'mass', 1000.),
    ('s sec second seconds সেকেন্ড', 'time', 1.), ('min minute minutes মিনিট', 'time', 60.),
    ('h hr hour hours ঘণ্টা ঘন্টা', 'time', 3600.), ('day days দিন', 'time', 86400.),
    ('km/h kmph km/hr কিমি/ঘণ্টা কিমি/ঘন্টা', 'speed', 1000 / 3600), ('m/s মি/সে মিটার/সেকেন্ড', 'speed', 1.),
    ('টাকা tk taka ৳ bdt', 'money', 1.), ('পয়সা paisa', 'money', .01),
    ('° degree degrees ডিগ্রি', 'angle', 1.), ('% percent শতাংশ', 'percent', .01),
]:
    for n in names.split():
        UNITS[n.replace('_', ' ')] = (dim, factor)
UNIT_KEYS = sorted(UNITS, key=len, reverse=True)
UNIT_KEYS_CF = {k.casefold(): k for k in UNIT_KEYS}


class ParseError(ValueError):
    pass


def normalize(s):
    s = latex_to_plain(unicodedata.normalize('NFC', str(s or '')))
    # Superscripts first: NFKC would turn x² into x2 (x times 2).
    s = re.sub('[' + ''.join(SUPER) + ']+', lambda m: '^(' + ''.join(SUPER[c] for c in m.group(0)) + ')', s)
    s = unicodedata.normalize('NFKC', s).translate(BN_DIGITS)
    for a, b in [('−', '-'), ('–', '-'), ('—', '-'), ('×', '*'), ('·', '*'), ('⋅', '*'), ('÷', '/'),
                 ('√', 'sqrt'), ('π', 'pi'), ('**', '^'), ('：', ':')]:
        s = s.replace(a, b)
    return s.strip().rstrip('.।').strip()


# ------------------------------------------------------------------ parser
TOKEN = re.compile(r'\s*(?:(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\.\d+)|([A-Za-z]+)|(.))')


def tokenize(s):
    if len(s) > MAX_LEN:
        raise ParseError('too long')
    out = []
    for num, word, op in TOKEN.findall(s):
        if num:
            out.append(('num', num))
        elif word:
            w = word
            while w:  # split "2xy" -> x, y ; keep function names and pi whole
                for f in sorted(FUNCS | set(CONSTS), key=len, reverse=True):
                    if w.startswith(f):
                        out.append(('func' if f in FUNCS else 'const', f)); w = w[len(f):]; break
                else:
                    if len(word) > 3 and not any(word.startswith(f) for f in FUNCS | set(CONSTS)):
                        raise ParseError('word')
                    out.append(('var', w[0])); w = w[1:]
        elif op.strip():
            if op not in '+-*/^()%':
                raise ParseError('symbol ' + op)
            out.append(('op', op))
    return out


class Parser:
    def __init__(self, tokens):
        self.t, self.i, self.depth = tokens, 0, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, value=None):
        tok = self.peek()
        if tok[0] is None or (value is not None and tok[1] != value):
            raise ParseError('unexpected')
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.i != len(self.t):
            raise ParseError('trailing')
        return node

    def expr(self):
        self.depth += 1
        if self.depth > 60:
            raise ParseError('deep')
        node = self.term()
        while self.peek() in (('op', '+'), ('op', '-')):
            op = self.take()[1]; node = (op, node, self.term())
        self.depth -= 1
        return node

    def term(self):
        node = self.unary()
        while True:
            tok = self.peek()
            if tok in (('op', '*'), ('op', '/')):
                op = self.take()[1]; node = (op, node, self.unary())
            elif tok[0] in ('num', 'var', 'func', 'const') or tok == ('op', '('):
                node = ('*', node, self.unary())  # implicit multiplication: 2x, 3(x+1), (a)(b)
            else:
                return node

    def unary(self):
        if self.peek() in (('op', '-'), ('op', '+')):
            op = self.take()[1]; inner = self.unary()
            return ('neg', inner) if op == '-' else inner
        return self.power()

    def power(self):
        base = self.postfix()
        if self.peek() == ('op', '^'):
            self.take(); return ('^', base, self.unary())
        return base

    def postfix(self):
        node = self.atom()
        while self.peek() == ('op', '%'):
            self.take(); node = ('/', node, ('num', Fraction(100)))
        return node

    def atom(self):
        kind, value = self.take()
        if kind == 'num':
            return ('num', Fraction(value))
        if kind == 'var':
            return ('var', value)
        if kind == 'const':
            return ('const', value)
        if kind == 'func':
            if self.peek() == ('op', '('):
                return ('func', value, self.atom())
            return ('func', value, self.power())
        if (kind, value) == ('op', '('):
            node = self.expr(); self.take(')'); return node
        raise ParseError('atom')


def variables(node):
    if node[0] == 'var':
        return {node[1]}
    return set().union(*(variables(c) for c in node[1:] if isinstance(c, tuple))) if node[0] not in ('num', 'const') else set()


def evaluate(node, env):
    kind = node[0]
    if kind == 'num':
        return node[1]
    if kind == 'var':
        if node[1] not in env:
            raise ParseError('free variable')
        return env[node[1]]
    if kind == 'const':
        return CONSTS[node[1]]
    if kind == 'neg':
        return -evaluate(node[1], env)
    if kind == 'func':
        x = evaluate(node[2], env)
        if node[1] == 'sqrt':
            if x < 0:
                raise ParseError('sqrt of negative')
            if isinstance(x, Fraction):
                n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
                if n * n == x.numerator and d * d == x.denominator:
                    return Fraction(n, d)
            return math.sqrt(x)
        if node[1] == 'abs':
            return abs(x)
        if node[1] in ('log', 'ln'):
            if x <= 0:
                raise ParseError('log domain')
            return math.log10(x) if node[1] == 'log' else math.log(x)
        return getattr(math, node[1])(float(x))
    a, b = evaluate(node[1], env), evaluate(node[2], env)
    if kind == '+':
        return a + b
    if kind == '-':
        return a - b
    if kind == '*':
        return a * b
    if kind == '/':
        if b == 0:
            raise ParseError('division by zero')
        return a / b
    if kind == '^':
        if isinstance(b, Fraction) and b.denominator == 1 and abs(b) <= 64 and isinstance(a, Fraction) and abs(a) < 10**6:
            return a ** int(b) if (a != 0 or b >= 0) else _raise('zero power')
        if abs(float(b)) > 1000 or (float(a) < 0 and float(b) != int(float(b))):
            raise ParseError('power')
        return float(a) ** float(b)
    raise ParseError('node')


def _raise(msg):
    raise ParseError(msg)


def parse(text):
    """Parse a normalised expression; returns an AST or None."""
    try:
        return Parser(tokenize(text)).parse() if text.strip() else None
    except (ParseError, ValueError, ZeroDivisionError, RecursionError):
        return None


def value_of(text):
    node = parse(text)
    if node is None or variables(node):
        return None
    try:
        return evaluate(node, {})
    except (ParseError, ValueError, ZeroDivisionError, OverflowError):
        return None


def close(a, b, decimals=None):
    a, b = float(a), float(b)
    if decimals is not None:
        return round(a, decimals) == round(b, decimals) or abs(a - b) <= 10 ** -decimals / 2 + 1e-12
    return abs(a - b) <= 1e-9 + 1e-6 * max(abs(a), abs(b))


def _decimals(s):
    m = re.fullmatch(r'-?\d+\.(\d+)', s.strip())
    return len(m.group(1)) if m else None


# ------------------------------------------------------------------ answers
def strip_label(s):
    s = LABEL.sub('', s)
    m = re.fullmatch(r'\s*([A-Za-z])\s*=\s*(.+)', s)  # "x = 3" -> "3", but keep "y = 2x + 1"
    if m and not re.search(r'[A-Za-z]', re.sub(r'sqrt|pi|sin|cos|tan|log|ln|abs', '', m.group(2))):
        return m.group(2).strip()
    return s.strip()


def split_unit(s):
    """'5 cm' -> ('5', 'cm'); '৳ 20' -> ('20', '৳'); '3' -> ('3', None)."""
    s = s.strip()
    low = s.casefold()
    for key_cf, key in UNIT_KEYS_CF.items():
        if low.endswith(key_cf):
            head = s[:len(s) - len(key_cf)].strip()
            if head and value_of(head) is not None:
                return head, key
        if low.startswith(key_cf):
            tail = s[len(key_cf):].strip()
            if tail and value_of(tail) is not None:
                return tail, key
    for key in UNIT_KEYS:  # case-sensitive symbols such as "L", "mL"
        if s.endswith(key) and s[:-len(key)].strip() and value_of(s[:-len(key)].strip()) is not None:
            return s[:-len(key)].strip(), key
    return s, None


def parts(s):
    s = s.replace('±', '+-')
    items = [p for p in re.split(r'\s*(?:,|;|\s+or\s+|\s+and\s+|\s+অথবা\s+|\s+বা\s+|\s+ও\s+|\s+এবং\s+)\s*', s) if p.strip()]
    out = []
    for p in items:
        p = strip_label(p)
        if p.startswith('+-'):
            out += [p[2:], '-' + p[2:]]
        else:
            out.append(p)
    return out


def _one(pred, ref):
    """Compare single values. Returns (equal or None, method, unit_status)."""
    pv, pu = split_unit(pred)
    rv, ru = split_unit(ref)
    a, b = value_of(pv), value_of(rv)
    unit = None
    if ru:
        unit = 'ok' if pu and UNITS[pu][0] == UNITS[ru][0] else 'missing' if not pu else 'mismatch'
    if a is not None and b is not None:
        dec = _decimals(rv) if _decimals(pv) is None else _decimals(pv)
        if pu and ru and UNITS[pu][0] != UNITS[ru][0]:
            return False, 'unit', unit
        if pu and ru and UNITS[pu][0] == UNITS[ru][0]:
            return close(a * Fraction(UNITS[pu][1]), b * Fraction(UNITS[ru][1])) or close(a, b, dec), 'unit', unit
        if (ru and UNITS[ru][0] == 'percent' and not pu) or (pu and UNITS[pu][0] == 'percent' and not ru):
            scaled = close(a, b * Fraction(1, 100)) if ru else close(a * Fraction(1, 100), b)
            return close(a, b, dec) or scaled, 'percent', unit
        return close(a, b, dec), 'exact' if isinstance(a, Fraction) and isinstance(b, Fraction) else 'numeric', unit
    return _symbolic(pv, rv), 'symbolic', unit


def _symbolic(pred, ref, trials=6):
    """Equal as functions of their variables (or as equations up to a non-zero factor)?"""
    def side(s):
        if s.count('=') == 1:
            l, r = s.split('=')
            ln, rn = parse(l), parse(r)
            return ('-', ln, rn) if ln and rn else None, True
        return parse(s), False
    (p, peq), (r, req) = side(pred), side(ref)
    if p is None or r is None or peq != req:
        return None
    names = sorted(variables(p) | variables(r))
    if not names:
        return None
    rng = random.Random(7)
    ratios = []
    for _ in range(trials):
        env = {n: Fraction(rng.randint(-40, 40), rng.randint(1, 9)) + Fraction(1, 7) for n in names}
        try:
            x, y = evaluate(p, env), evaluate(r, env)
        except (ParseError, ValueError, ZeroDivisionError, OverflowError):
            return None
        if not peq:
            if not close(x, y):
                return False
        elif close(y, 0):
            if not close(x, 0):
                return False
        else:
            ratios.append(x / y)
    return all(close(q, ratios[0]) for q in ratios) and not close(ratios[0], 0) if peq and ratios else True


def equivalent(pred, ref):
    """Compare a predicted final answer with the reference.

    Returns {'equal': True/False/None, 'method': ..., 'unit': 'ok'|'missing'|'mismatch'|None}.
    None means neither side could be interpreted mathematically; callers fall back to strings."""
    p, r = normalize(pred), normalize(ref)
    if not p or not r:
        return {'equal': False if r else None, 'method': 'empty', 'unit': None}
    if p.casefold() == r.casefold() or strip_label(p).casefold() == strip_label(r).casefold():
        return {'equal': True, 'method': 'string', 'unit': 'ok' if split_unit(strip_label(r))[1] else None}
    ps, rs = parts(p), parts(r)
    if len(rs) > 1 or len(ps) > 1:
        if len(ps) != len(rs):
            return {'equal': False, 'method': 'set', 'unit': None}
        remaining, units = list(ps), []
        for x in rs:
            hit = next((y for y in remaining if _one(y, x)[0]), None)
            if hit is None:
                return {'equal': False, 'method': 'set', 'unit': None}
            remaining.remove(hit); units.append(_one(hit, x)[2])
        return {'equal': True, 'method': 'set', 'unit': 'ok' if all(u in (None, 'ok') for u in units) else 'missing'}
    eq, method, unit = _one(strip_label(p), strip_label(r))
    return {'equal': eq, 'method': method, 'unit': unit}


def extract_final(text):
    m = FINAL.findall(text or '')
    return m[-1].strip() if m else None


def fallback_final(text):
    """Final value when no <final> tag exists, accepted only from unambiguous forms: a labelled
    line near the end ('উত্তর: 5', 'Therefore x = 3') or a single-variable assignment ('x = 3').
    The right-hand side of other equations (e.g. '2x = 6') is an intermediate value and is ignored."""
    lines = [l.strip() for l in (text or '').splitlines() if l.strip()]
    for line in reversed(lines[-3:]):
        plain = normalize(line)
        m = LABEL.match(plain)
        if m and plain[m.end():].strip():
            return plain[m.end():].strip()
        m = re.search(r'(?:^|\s)([A-Za-z])\s*=\s*([^=]{1,40})$', plain)
        if m and value_of(split_unit(m.group(2).strip())[0]) is not None:
            return m.group(2).strip()
    return None


# ------------------------------------------------------------------ reasoning checks
MATHY = re.compile(r'[0-9A-Za-z\s.+\-*/^()%]+')
FUNC_WORDS = FUNCS | set(CONSTS)


def _clean_side(s, keep='right'):
    """Trim words around an equation side: 'Subtract 5: 2x' -> '2x'."""
    tokens = s.strip().split()
    def good(t):
        if re.search(r'[^0-9A-Za-z.+\-*/^()%]', t):
            return False  # Bangla words and other prose
        return not re.search(r'[A-Za-z]{2,}', t) or any(t.startswith(f) for f in FUNC_WORDS)
    if keep == 'right':
        while tokens and not good(tokens[0]):
            tokens.pop(0)
        idx = max([i for i, t in enumerate(tokens) if not good(t)], default=-1)
        tokens = tokens[idx + 1:]
    else:
        idx = next((i for i, t in enumerate(tokens) if not good(t)), len(tokens))
        tokens = tokens[:idx]
    return ' '.join(tokens).strip()


def equations(text):
    """Yield chains of equal expressions found in running text, e.g. '2x = 11 - 5 = 6'."""
    for line in re.split(r'[\n;।]|⇒|=>|→|∴|,\s|\.\s+|:\s', normalize(text)):
        if '=' not in line or any(x in line for x in ('<', '>', '≤', '≥', '≠')):
            continue
        segs = line.split('=')
        chain = [_clean_side(segs[0], 'right')] + [_clean_side(x, 'left') for x in segs[1:-1]] + [_clean_side(segs[-1], 'left')]
        chain = [re.sub(r'[:\s]+$', '', c) for c in chain]
        if all(chain) and all(MATHY.fullmatch(c) for c in chain):
            yield chain


def _final_env(final):
    if final is None:
        return None
    v, _ = split_unit(strip_label(normalize(final)))
    val = value_of(v)
    return val


def check_steps(answer, final=None):
    """Verify each 'a = b' step: pure arithmetic is evaluated; steps with one variable are
    checked by substituting the final value. Returns counts and the first failing step."""
    checked = ok = 0
    first_error = None
    value = _final_env(final)
    for chain in equations(answer):
        nodes = [parse(c) for c in chain]
        if any(n is None for n in nodes):
            continue
        names = set().union(*(variables(n) for n in nodes))
        if len(names) > 1 or (names and value is None):
            continue
        env = {names.pop(): value} if names else {}
        for (a, na), (b, nb) in zip(zip(chain, nodes), zip(chain[1:], nodes[1:])):
            if na[0] == 'var' and not variables(nb):
                continue  # "x = 3" is the claim itself, not a checkable step
            try:
                good = close(evaluate(na, env), evaluate(nb, env))
            except (ParseError, ValueError, ZeroDivisionError, OverflowError):
                continue
            checked += 1; ok += good
            if not good and first_error is None:
                first_error = f'{a} = {b}'
    return {'steps_checked': checked, 'steps_ok': ok, 'first_error': first_error}


def question_satisfied(question, final):
    """Substitute the predicted final value (or each value of a set) into the question's
    one-variable equations. True/False, or None if nothing was checkable."""
    if not final:
        return None
    values = [value_of(split_unit(p)[0]) for p in parts(normalize(final))]
    if not values or any(v is None for v in values):
        return None
    results = []
    for chain in equations(question):
        if len(chain) != 2:
            continue
        a, b = parse(chain[0]), parse(chain[1])
        if a is None or b is None:
            continue
        names = variables(a) | variables(b)
        if len(names) != 1:
            continue
        name = names.pop()
        try:
            results.append(all(close(evaluate(a, {name: v}), evaluate(b, {name: v})) for v in values))
        except (ParseError, ValueError, ZeroDivisionError, OverflowError):
            continue
    return all(results) if results else None
