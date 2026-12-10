/* Answer renderer shared by the web interface and exported HTML reports.
 *
 * Turns model text into readable chat output: paragraphs, lists, headings, bold/italic/code,
 * LaTeX formulas ($...$, $$...$$, \(...\), \[...\]) typeset with KaTeX as MathML, plain-text
 * powers (x^2 -> x²-style superscripts), <think> blocks removed and <final> shown as a chip.
 * Everything is built with DOM nodes and textContent: model output can never inject HTML.
 */
(function (root) {
  'use strict';
  const BLOCK_MATH = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g;
  // Inline $...$ follows the Pandoc rule (no space just inside the dollars, no digit right after),
  // so prices such as "$5 and $10" stay plain text.
  const INLINE = /\\\(([\s\S]+?)\\\)|\$(?=\S)([^$\n]{1,400}?)(?<=\S)\$(?!\d)|`([^`\n]+)`|\*\*(?=\S)([^\n]+?)(?<=\S)\*\*|(^|[\s(])\*(?=[^\s*])([^*\n]*?[A-Za-z\u0980-\u09ff][^*\n]*?)(?<=\S)\*(?=$|[\s.,;:!?)])/g;
  const POWER = /([0-9A-Za-z\u0980-\u09ff)\]])\^(\{[^{}\n]{1,24}\}|\([^()\n]{1,24}\)|-?[0-9A-Za-z\u0980-\u09ff]{1,4})/g;
  const OPTIONS = { output: 'mathml', throwOnError: false, trust: false, strict: 'ignore', maxSize: 20, maxExpand: 300 };

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function math(src, display) {
    const node = el(display ? 'div' : 'span', display ? 'math-block' : 'math');
    const katex = root.katex;
    if (katex) {
      try { katex.render(src.trim(), node, Object.assign({ displayMode: display }, OPTIONS)); return node; } catch (e) { /* fall through */ }
    }
    node.textContent = src.trim();  // KaTeX unavailable: show the formula without its $ delimiters
    return node;
  }

  function plain(text, parent) {
    // "sqrt(x)" -> "√(x)"; "x^2" -> x with superscript 2
    text = text.replace(/\bsqrt\s*(?=\()/g, '√');
    let last = 0, m;
    const re = new RegExp(POWER.source, 'g');  // own instance: callers may be recursive
    while ((m = re.exec(text))) {
      parent.appendChild(document.createTextNode(text.slice(last, m.index) + m[1]));
      let exp = m[2];
      if (/^[{(].*[})]$/.test(exp)) exp = exp.slice(1, -1);
      parent.appendChild(el('sup', null, exp));
      last = m.index + m[0].length;
    }
    parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function inline(text, parent) {
    let last = 0, m;
    const re = new RegExp(INLINE.source, 'g');  // own instance: bold/italic recurse into inline()
    while ((m = re.exec(text))) {
      const lead = m[5] || '';
      plain(text.slice(last, m.index) + lead, parent);
      if (m[1] !== undefined || m[2] !== undefined) parent.appendChild(math(m[1] !== undefined ? m[1] : m[2], false));
      else if (m[3] !== undefined) parent.appendChild(el('code', null, m[3]));
      else if (m[4] !== undefined) { const b = el('strong'); inline(m[4], b); parent.appendChild(b); }
      else if (m[6] !== undefined) { const i = el('em'); inline(m[6], i); parent.appendChild(i); }
      last = m.index + m[0].length;
    }
    plain(text.slice(last), parent);
    return parent;
  }

  function blocks(text, parent) {
    const lines = text.split('\n');
    let para = null, list = null, code = null;
    const close = () => { para = null; list = null; };
    for (const raw of lines) {
      const line = raw.replace(/\s+$/, '');
      if (code) {
        if (/^\s*```/.test(line)) { code = null; } else { code.textContent += (code.textContent ? '\n' : '') + raw; }
        continue;
      }
      if (/^\s*```/.test(line)) { close(); code = el('pre', 'code'); parent.appendChild(code); continue; }
      if (!line.trim()) { close(); continue; }
      const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
      if (heading) { close(); parent.appendChild(inline(heading[1], el('p', 'md-heading'))); continue; }
      const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
      const number = line.match(/^\s*([0-9]+|[০-৯]+)[.)]\s+(.*)$/);
      if (bullet || number) {
        const tag = bullet ? 'ul' : 'ol';
        if (!list || list.tagName.toLowerCase() !== tag) { para = null; list = el(tag); parent.appendChild(list); }
        list.appendChild(inline(bullet ? bullet[1] : number[2], el('li')));
        continue;
      }
      if (list && /^\s{2,}/.test(raw) && list.lastChild) {  // continuation of a list item
        list.lastChild.appendChild(el('br')); inline(line.trim(), list.lastChild); continue;
      }
      list = null;
      if (!para) { para = el('p'); parent.appendChild(para); } else { para.appendChild(el('br')); }
      inline(line, para);
    }
  }

  function renderAnswer(target, text) {
    target.textContent = '';
    target.classList.add('md');
    let body = String(text || '').replace(/<think>[\s\S]*?(<\/think>|$)/g, '');
    const finals = [];
    body = body.replace(/<final>([\s\S]*?)(<\/final>|$)/g, (_, v) => { if (v.trim()) finals.push(v.trim()); return ''; });
    let last = 0, m;
    const re = new RegExp(BLOCK_MATH.source, 'g');
    while ((m = re.exec(body))) {
      blocks(body.slice(last, m.index), target);
      target.appendChild(math(m[1] !== undefined ? m[1] : m[2], true));
      last = m.index + m[0].length;
    }
    blocks(body.slice(last), target);
    for (const f of finals) {
      const chip = el('div', 'final');
      chip.appendChild(el('span', 'final-label', (root.BNQA && root.BNQA.finalLabel) || 'Final answer'));
      inline(f, chip);
      target.appendChild(chip);
    }
    return target;
  }

  root.BNQA = Object.assign(root.BNQA || {}, { renderAnswer: renderAnswer, renderInline: inline });
})(typeof window !== 'undefined' ? window : this);
