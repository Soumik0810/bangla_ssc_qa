"""Plain-text handling of mathematical notation.

`latex_to_plain` turns the LaTeX that models (and OCR tools) often emit - `$\\frac{1}{2}$`,
`\\sqrt{x}`, `x^{2}` - into readable Unicode text such as `(1)/(2)`, `√(x)`, `x²`. It is used
for scoring (so `$x = 3$` and `x = 3` compare equal) and, optionally, to clean datasets on import.
It is deliberately a small rewrite system, not a full TeX parser: unknown commands lose only
their backslash, so no text is ever dropped.
"""
import re

SUPERSCRIPT = str.maketrans('0123456789+-=()n', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ')
SUBSCRIPT = str.maketrans('0123456789+-=()', '₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎')
SYMBOLS = {
    'times': '×', 'div': '÷', 'cdot': '·', 'pm': '±', 'mp': '∓', 'leq': '≤', 'le': '≤', 'geq': '≥',
    'ge': '≥', 'neq': '≠', 'ne': '≠', 'approx': '≈', 'equiv': '≡', 'infty': '∞', 'pi': 'π',
    'theta': 'θ', 'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'Delta': 'Δ', 'lambda': 'λ',
    'mu': 'μ', 'sigma': 'σ', 'phi': 'φ', 'omega': 'ω', 'degree': '°', 'circ': '°', 'therefore': '∴',
    'because': '∵', 'Rightarrow': '⇒', 'rightarrow': '→', 'to': '→', 'Leftrightarrow': '⇔', 'in': '∈',
    'cup': '∪', 'cap': '∩', 'subset': '⊂', 'angle': '∠', 'triangle': '△', 'perp': '⊥', 'parallel': '∥',
    'sum': 'Σ', 'prod': 'Π', 'int': '∫', 'partial': '∂', 'ldots': '…', 'cdots': '⋯', 'dots': '…',
    'sin': 'sin', 'cos': 'cos', 'tan': 'tan', 'log': 'log', 'ln': 'ln',
}
SPACES = re.compile(r'\\(?:,|;|:|!|quad|qquad| )')
DELIMS = re.compile(r'\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]', re.S)


def _group(s, i):
    """Return (content, end) of the brace group starting at s[i] == '{' (or a single token)."""
    if i < len(s) and s[i] == '{':
        depth = 0
        for j in range(i, len(s)):
            depth += (s[j] == '{') - (s[j] == '}')
            if depth == 0:
                return s[i + 1:j], j + 1
        return s[i + 1:], len(s)
    if i < len(s) and s[i] == '\\':
        m = re.match(r'\\[A-Za-z]+', s[i:])
        if m:
            return m.group(0), i + len(m.group(0))
        return s[i:i + 2], i + 2
    return s[i:i + 1], i + 1


def _wrap(x):
    x = x.strip()
    return x if re.fullmatch(r'[\w.\u0980-\u09ff]+', x) else f'({x})'


def _script(content, table):
    plain = convert(content)
    converted = plain.translate(table)
    # Use Unicode super/subscripts only when every character has one; otherwise ^(...) / _(...).
    ok = all(c in '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎' for c in converted)
    return converted if ok else None, plain


def convert(tex):
    """Convert the inside of a LaTeX math span to plain Unicode text."""
    out, i = [], 0
    tex = SPACES.sub(' ', tex)
    while i < len(tex):
        c = tex[i]
        if c == '\\':
            m = re.match(r'\\([A-Za-z]+)', tex[i:])
            if not m:
                out.append(tex[i + 1:i + 2]); i += 2; continue
            name, i = m.group(1), i + len(m.group(0))
            if name in ('frac', 'dfrac', 'tfrac'):
                num, i = _group(tex, i); den, i = _group(tex, i)
                out.append(_wrap(convert(num)) + '/' + _wrap(convert(den)))
            elif name == 'sqrt':
                index = ''
                if i < len(tex) and tex[i] == '[':
                    j = tex.find(']', i); index, i = tex[i + 1:j], j + 1
                body, i = _group(tex, i)
                out.append((index.translate(SUPERSCRIPT) if index else '') + '√' + _wrap(convert(body)))
            elif name in ('text', 'mathrm', 'mathbf', 'mathit', 'textbf', 'operatorname', 'mbox', 'boxed'):
                body, i = _group(tex, i); out.append(convert(body))
            elif name in ('left', 'right', 'big', 'Big', 'bigg', 'displaystyle'):
                continue
            else:
                out.append(SYMBOLS.get(name, name))
        elif c in '^_':
            body, i = _group(tex, i + 1)
            short, plain = _script(body, SUPERSCRIPT if c == '^' else SUBSCRIPT)
            out.append(short if short is not None else c + _wrap(plain))
        elif c in '{}':
            i += 1
        else:
            out.append(c); i += 1
    return re.sub(r'[ \t]+', ' ', ''.join(out)).strip()


def latex_to_plain(text):
    """Replace every $...$, $$...$$, \\(...\\) and \\[...\\] span with plain Unicode math."""
    if not text or ('$' not in text and '\\' not in text):
        return text or ''
    text = DELIMS.sub(lambda m: convert(next(g for g in m.groups() if g is not None)), text)
    # Bare commands outside delimiters (common in OCR output), e.g. "x \\times 2".
    if '\\' in text:
        text = re.sub(r'\\(?:frac|sqrt|[A-Za-z]+)(?:\{[^{}]*\}|\[[^\]]*\])*',
                      lambda m: convert(m.group(0)), text)
    return text
