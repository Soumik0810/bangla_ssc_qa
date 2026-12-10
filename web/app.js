'use strict';
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(props)) { if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v); } e.append(...kids.filter(x => x != null)); return e; };
const num = id => Number($(id).value);
const fmt = (v, d = 3) => typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—';
const pct = v => typeof v === 'number' ? Math.round(v * 100) + '%' : '—';
let S = null, currentJob = null, report = null, runDetail = null, lastAnswer = null, lastCompare = null, pollBusy = false, detected = null, live = null;
const askSel = new Set(), benchSel = new Set();
const MODE_ORDER = ['raw', 'finetuned', 'rag_raw', 'rag_finetuned'];
const label = m => (S && S.mode_labels[m]) || m;
const modelName = k => S.models[k].repo.split('/')[1];
const ACTION = { chat: 'Answer', compare: 'Comparison', benchmark: 'Benchmark', train: 'Training', train_all: 'Training of all models', index: 'Index build',
  resume_train: 'Resumed training', resume_benchmark: 'Resumed benchmark' };
const PCT = new Set(['script_match', 'final_answer_exact', 'final_answer_equiv', 'question_satisfied', 'step_accuracy', 'vote_equiv', 'pass_at_k', 'unit_ok']);
const ROLES = [['question', 'Question'], ['answer', 'Solution / answer'], ['final_answer', 'Final answer'], ['source', 'Source / exam'], ['id', 'Row ID'], ['question_image', 'Question image'], ['answer_image', 'Answer image'], ['relevant_ids', 'Relevant IDs']];
const render = (node, text) => (window.BNQA && BNQA.renderAnswer ? BNQA.renderAnswer(node, text) : (node.textContent = text, node));
function memoryHint(key) {
  const m = S.models[key]; if (!m) return '';
  return `${m.repo} · ${m.license}. Needs about ${m.vram_16bit_gb} GB of GPU memory in 16-bit, ${m.vram_4bit_gb} GB in 4-bit (plus training overhead).` +
    (m.gated ? ' Gated download: accept the licence on Hugging Face and log in first.' : '') + (m.params_b >= 7 ? ' On GPUs under 16 GB choose 4-bit weights.' : '');
}

function notice(text, error = false) { $('notice').textContent = text || ''; $('notice').classList.toggle('error', !!error); }
async function api(path, data) {
  const r = await fetch(path, data === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-BNQA-Token': S.token }, body: JSON.stringify(data) });
  const value = await r.json(); if (!r.ok) throw new Error(value.error || r.statusText); return value;
}
function options(id, entries, empty = 'Select…') {
  const s = $(id), prev = s.value; s.replaceChildren();
  if (empty !== null) s.append(el('option', { value: '', text: empty }));
  for (const [value, text] of entries) s.append(el('option', { value, text }));
  if ([...s.options].some(o => o.value === prev)) s.value = prev;
  return s;
}
function list(id, items, empty) {
  const ul = $(id); ul.replaceChildren();
  if (!items || !items.length) { if (empty) ul.append(el('li', { class: 'empty', text: empty })); return; }
  for (const t of items) ul.append(el('li', { text: t }));
}
function facts(id, pairs) { const dl = $(id); dl.replaceChildren(); for (const [k, v] of pairs) if (v != null && v !== '') dl.append(el('div', {}, el('dt', { text: k }), el('dd', { text: String(v) }))); }
function download(blob, name) { const a = el('a', { href: URL.createObjectURL(blob), download: name }); document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
function progressBar(id, done, total, text) {
  const box = $(id); if (done == null || !total) { box.classList.add('hidden'); return; }
  box.classList.remove('hidden'); box.querySelector('span').style.width = Math.min(100, 100 * done / total) + '%';
  const p = box.querySelector('p'); if (p) p.textContent = text || '';
}

// ---------- context & availability
const ds = () => $('dataset').value;
const adaptersFor = model => S.runs.filter(r => r.dataset === ds() && r.model === model && r.status === 'completed');
function available(model, mode) {
  if (!ds()) return [false, 'Choose a dataset first'];
  if (mode.includes('finetuned') && !adaptersFor(model).length) return [false, 'Train this model first'];
  if (mode.startsWith('rag') && !$('index').value) return [false, 'Build a RAG index first'];
  return [true, ''];
}
function settings() {
  if (!ds()) throw new Error('Import a dataset or use the sample first.');
  return { dataset: ds(), index: $('index').value || null, device: $('device').value, quantization: $('quantization').value,
    max_new_tokens: num('maxNew'), context_limit: num('context'), top_k: num('topK'), temperature: num('temperature'), repetition_penalty: num('repPen'), seed: num('seed') };
}

// ---------- model × mode matrix (shared by Ask and Benchmark)
function renderMatrix(id, sel) {
  const box = $(id); box.replaceChildren(el('div', { class: 'head' }));
  for (const mode of MODE_ORDER) box.append(el('div', { class: 'head' }, el('button', { type: 'button', text: label(mode), title: 'Toggle column',
    onclick: () => toggleMany(id, sel, Object.keys(S.models).map(m => [m, mode])) })));
  for (const [key, m] of Object.entries(S.models)) {
    box.append(el('div', { class: 'rowhead' }, el('button', { type: 'button', class: 'ghost small', text: modelName(key), title: 'Toggle row',
      onclick: () => toggleMany(id, sel, MODE_ORDER.map(x => [key, x])) }), el('small', { text: `${m.size} · ${m.family}${S.local_weights.includes(key) ? ' · local weights' : ''}` })));
    for (const mode of MODE_ORDER) {
      const [ok, why] = available(key, mode), k = key + '|' + mode;
      if (!ok) sel.delete(k);
      box.append(el('button', { type: 'button', class: 'cell', 'aria-pressed': String(sel.has(k)), title: ok ? `${modelName(key)} · ${label(mode)}` : why,
        text: ok ? (sel.has(k) ? 'Selected' : 'Select') : why, ...(ok ? {} : { disabled: '' }),
        onclick: () => { sel.has(k) ? sel.delete(k) : sel.add(k); renderMatrix(id, sel); } }));
    }
  }
}
function toggleMany(id, sel, pairs) {
  const keys = pairs.filter(([m, x]) => available(m, x)[0]).map(([m, x]) => m + '|' + x);
  const allOn = keys.every(k => sel.has(k)); keys.forEach(k => allOn ? sel.delete(k) : sel.add(k)); renderMatrix(id, sel);
}
const combos = sel => [...sel].map(k => k.split('|'));

// ---------- state
async function refresh() {
  S = await api('/api/state');
  const slots = S.gpu_mode ? `${S.slots.length} GPU slot(s), ${S.slots.filter(x => !x.job).length} free` : 'CPU';
  $('status').textContent = S.demo ? 'Demo mode: retrieval preview only, no models are loaded or trained'
    : `Local backend ready · ${slots}${S.warm_worker ? ' · a model is loaded in memory' : ''}${S.local_weights.length ? ` · local weights for ${S.local_weights.length} model(s)` : ''}`;
  renderQueue();
  options('dataset', S.datasets.map(d => [d.id, `${d.name} (${d.counts.train} train / ${d.counts.validation} val / ${d.counts.test} test)`]), 'No dataset yet');
  if (!ds() && S.datasets.length) $('dataset').value = S.datasets[S.datasets.length - 1].id;
  const models = Object.entries(S.models).map(([k, m]) => [k, `${modelName(k)} (${m.size})`]);
  options('model', models, null); options('trainModel', models, null);
  options('jobSelect', [...S.jobs].reverse().map(j => [j.id, `${ACTION[j.action] || j.action}${j.summary && typeof j.summary === 'string' && j.summary !== j.action ? ' (' + j.summary + ')' : ''}: ${j.status}, ${new Date((j.started || j.created) * 1000).toLocaleTimeString()}`]), 'Recent jobs');
  ['trainOne', 'trainAll', 'benchmark'].forEach(id => $(id).disabled = S.demo);
  if (!currentJob && S.active) currentJob = S.active;
  $('modelHint').textContent = memoryHint($('trainModel').value); $('askHint').textContent = memoryHint($('model').value);
  updateContext();
}
function updateContext() {
  const d = S.datasets.find(x => x.id === ds());
  renderAudit(d);
  options('index', S.indexes.filter(x => x.dataset === ds()).map(x => [x.id, `${x.method === 'bm25' ? 'BM25' : 'Hybrid'} (${x.chunks} passages)`]), 'No index (RAG modes off)');
  if (!$('index').value && $('index').options.length > 1) $('index').selectedIndex = $('index').options.length - 1;
  const ad = adaptersFor($('model').value).reverse();
  options('adapter', ad.map(r => [r.id, `${new Date((r.finished || r.started) * 1000).toLocaleString()} (val. loss ${fmt(r.final_validation_loss)})`]), ad.length ? null : 'No adapter for this model yet');
  const runs = S.runs.filter(r => r.dataset === ds());
  options('runSelect', [...runs].reverse().map(r => [r.id, `${modelName(r.model)}, ${r.status}, ${new Date(r.started * 1000).toLocaleString()}`]), runs.length ? null : 'No runs yet');
  renderRunTable(runs);
  const reportLabel = r => `${new Date(r.created * 1000).toLocaleString()} · ${r.status}${r.completed_combinations != null ? ` · ${r.completed_combinations}/${r.requested_combinations} combinations` : ''} · n=${r.test_ids.length}${r.samples > 1 ? ` × ${r.samples}` : ''}`;
  const reps = S.reports.filter(r => r.dataset === ds());
  options('reportSelect', [...reps].reverse().map(r => [r.id, reportLabel(r)]), reps.length ? null : 'No reports yet');
  options('combineSelect', S.reports.filter(r => r.status === 'completed').reverse().map(r => [r.id, `${reportLabel(r)} · ${(S.datasets.find(d => d.id === r.dataset) || {}).name || r.dataset} (seed ${r.dataset_seed ?? '?'})`]), null);
  renderMatrix('askMatrix', askSel); renderMatrix('benchMatrix', benchSel);
  if ($('runSelect').value && (!runDetail || runDetail.id !== $('runSelect').value)) loadRun($('runSelect').value).catch(e => notice(e.message, true));
  if (!$('runSelect').value) { runDetail = null; drawCurve(); }
  if ($('reportSelect').value && (!report || report.id !== $('reportSelect').value)) loadReport($('reportSelect').value).catch(e => notice(e.message, true));
}
function renderAudit(d) {
  const box = $('audit'); box.replaceChildren();
  if (!d) { box.append(el('p', { class: 'empty', text: 'Import a file or use the sample to see split sizes, scripts and warnings.' })); return; }
  const dl = el('dl'); for (const [k, v] of [['Train', d.counts.train], ['Validation', d.counts.validation], ['Test', d.counts.test], ['Source groups', d.groups], ['Duplicates removed', d.duplicate_pairs_removed], ['Rows rejected', d.rejected_rows.length]]) dl.append(el('div', {}, el('dt', { text: k }), el('dd', { text: String(v) })));
  const scripts = Object.entries(d.scripts).map(([k, v]) => `${k.replace(/_/g, ' ')}: ${v}`).join(', ');
  const cm = d.column_mapping || {}, fa = d.final_answers;
  const mapped = Object.entries(cm).filter(([, v]) => v).map(([k, v]) => `${k.replace(/_/g, ' ')} ← ${v}`).join(' · ');
  box.append(dl, el('p', { text: `Scripts: ${scripts}. File: ${d.name}${d.source_format ? ` (${d.source_format})` : ''}. Split seed ${d.seed}.` }),
    mapped ? el('p', { class: 'hint', text: 'Columns: ' + mapped }) : null,
    fa ? el('p', { class: 'hint', text: `Final answers: ${fa.column} from the file, ${fa.derived} read from solutions, ${fa.missing} missing.` }) : null,
    el('ul', {}, ...d.warnings.map(w => el('li', { text: w })),
    ...d.rejected_rows.slice(0, 5).map(r => el('li', { text: `Row ${r.row} rejected: ${r.reason}` }))));
}

// ---------- training
function renderRunTable(runs) {
  const tb = $('runTable'); tb.replaceChildren();
  if (!runs.length) { tb.append(el('tr', {}, el('td', { colspan: '8', class: 'empty', text: 'No training runs for this dataset yet.' }))); return; }
  for (const r of [...runs].reverse()) {
    const a = r.initial_validation_loss, b = r.final_validation_loss, t = r.tokenization || {};
    tb.append(el('tr', {}, el('td', { text: modelName(r.model) }), el('td', {}, el('span', { class: 'pill ' + r.status, text: r.status })),
      el('td', { class: 'num', text: fmt(a) }), el('td', { class: 'num', text: fmt(b) }),
      el('td', { class: 'num', text: a && b ? ((b - a) / a * 100).toFixed(1) + '%' : '—' }),
      el('td', { class: 'num', text: t.train_used != null ? `${t.train_used} / ${(t.train_skipped_ids || []).length}` : '—' }),
      el('td', { class: 'num', text: r.duration_seconds ? (r.duration_seconds / 60).toFixed(1) : '—' }),
      el('td', {}, el('button', { type: 'button', class: 'ghost small', text: 'View', onclick: () => { $('runSelect').value = r.id; loadRun(r.id); } }),
        r.resumable && r.status !== 'running' ? el('button', { type: 'button', class: 'small', text: 'Resume', onclick: () => start('resume_train', { run: r.id, gpus: num('gpus') }).catch(e => notice(e.message, true)) }) : null)));
  }
}
async function loadRun(id) {
  if (!id) return; runDetail = await api('/api/run/' + id); drawCurve();
  const r = runDetail, t = r.tokenization || {}, p = t.profile || {}, c = r.config || {};
  facts('runFacts', [['Model', modelName(r.model)], ['Status', r.status], ['Val. loss before', fmt(r.initial_validation_loss)], ['Val. loss after', fmt(r.final_validation_loss)],
    ['Epochs / LR', `${c.epochs} / ${c.learning_rate}`], ['LoRA', `rank ${c.rank || 8}, ${(c.lora_targets || 'attention').replace('_', ' ')}`],
    ['Rows used', t.train_used], ['Rows skipped', t.train_skipped_ids ? t.train_skipped_ids.length : null], ['Tokens p95', p.tokens_p95],
    ['Trainable params', r.trainable_parameters ? r.trainable_parameters.toLocaleString() : null], ['Minutes', r.duration_seconds ? (r.duration_seconds / 60).toFixed(1) : null],
    ['Peak GPU', r.peak_gpu_gib ? r.peak_gpu_gib.toFixed(1) + ' GiB' : null]]);
  list('runNotes', ['failed', 'interrupted', 'cancelled'].includes(r.status) ? [`Run ${r.status}: ${r.error || r.reason || 'see job log'}`,
    r.resumable ? 'A complete checkpoint exists, so this run can continue where it stopped.' : 'No complete checkpoint was saved; start a new run.'] : r.takeaways, 'Takeaways appear when the run finishes.');
  $('resumeRun').classList.toggle('hidden', !(r.resumable && r.status !== 'running' && r.status !== 'completed'));
  const pr = r.progress; progressBar('runProgress', r.status === 'running' && pr ? pr.step : null, pr && pr.total, pr ? `Step ${pr.step} of ${pr.total}${pr.eta_seconds ? `, about ${Math.ceil(pr.eta_seconds / 60)} min left` : ''}` : '');
}
function drawCurve() {
  const cv = $('lossChart'), dpr = window.devicePixelRatio || 1, W = 720, H = 300;
  cv.width = W * dpr; cv.height = H * dpr; const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);
  const css = getComputedStyle(document.body), color = n => css.getPropertyValue(n).trim();
  ctx.font = '12px ' + css.fontFamily; ctx.fillStyle = color('--muted');
  const pts = runDetail ? (runDetail.curve || []).filter(r => Number.isFinite(r.loss) || Number.isFinite(r.eval_loss)) : [];
  if (!pts.length) { ctx.fillText(runDetail ? 'Waiting for the first logged step…' : 'Start a training run to see its loss curve.', 40, H / 2); return; }
  const L = 52, R = 16, T = 16, B = 38, maxX = Math.max(1, ...pts.map(r => r.step));
  const ys = pts.flatMap(r => [r.loss, r.eval_loss]).filter(Number.isFinite), lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo) * .1 || .1;
  const y0 = Math.max(0, lo - pad), y1 = hi + pad, X = s => L + s / maxX * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  ctx.strokeStyle = color('--line'); ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke(); ctx.fillText(v.toFixed(2), 6, Y(v) + 4); }
  ctx.fillText('0', L - 3, H - 20); ctx.fillText(String(maxX), W - R - 20, H - 20); ctx.fillText('optimizer steps', W / 2 - 40, H - 6);
  for (const [field, c] of [['loss', color('--train')], ['eval_loss', color('--val')]]) {
    const ps = pts.filter(r => Number.isFinite(r[field])); ctx.strokeStyle = c; ctx.fillStyle = c; ctx.lineWidth = 2; ctx.beginPath();
    ps.forEach((r, i) => i ? ctx.lineTo(X(r.step), Y(r[field])) : ctx.moveTo(X(r.step), Y(r[field]))); ctx.stroke();
    if (field === 'eval_loss') ps.forEach(r => { ctx.beginPath(); ctx.arc(X(r.step), Y(r[field]), 4, 0, 7); ctx.fill(); });
  }
}
function trainConfig() { return { ...settings(), model: $('trainModel').value, epochs: num('epochs'), max_length: num('maxLength'), rank: num('rank'), batch_size: num('batchSize'), accumulation: num('accumulation'), learning_rate: num('learningRate'), lora_targets: $('loraTargets').value, checkpoint_steps: num('checkpointSteps'), gpus: num('gpus') }; }

// ---------- ask & compare
function showAnswer(o) {
  lastAnswer = o; const a = $('answer'); a.classList.toggle('empty', !o.answer); render(a, o.answer || o.error || 'No answer.');
  facts('answerFacts', o.demo ? [['Mode', 'Demo excerpt']] : [['Model', modelName(o.model)], ['Mode', label(o.mode)], ['Seconds', fmt(o.generation_seconds, 2)],
    ['Tokens/s', fmt(o.tokens_per_second, 1)], ['Prompt tokens', o.input_tokens], ['Output tokens', o.output_tokens],
    ['Model load', o.cold_load ? fmt(o.load_seconds, 1) + ' s' : 'reused'], ['GPU memory', o.peak_gpu_gib ? fmt(o.peak_gpu_gib, 2) + ' GiB' : null]]);
  list('answerNotes', o.takeaways);
  $('sources').replaceChildren(...(o.sources || []).map((s, i) => el('div', { class: 'source' }, el('b', { text: `[S${i + 1}] ${s.source_id}` }), '\n' + s.text)));
  if (!(o.sources || []).length) $('sources').append(el('p', { class: 'empty', text: 'No passages were used for this answer.' }));
}
function showCompare(out) {
  lastCompare = out; list('compareNotes', out.takeaways); const g = $('compareGrid'); g.replaceChildren();
  for (const r of out.results) {
    const ok = r.status === 'completed';
    g.append(el('article', { class: ok ? '' : 'skip' }, el('h4', { text: `${modelName(r.model)} · ${label(r.mode)}` }),
      el('div', { class: 'meta', text: ok ? (r.demo ? 'demo excerpt' : `${fmt(r.generation_seconds, 2)} s, ${r.output_tokens} tokens${r.sources?.length ? `, ${r.sources.length} passages` : ''}${r.hit_output_limit ? ', hit output limit' : ''}`) : `${r.status}: ${r.reason}` }),
      ok ? render(el('div', { class: 'text' }), r.answer || '(empty)') : null,
      ok && r.takeaways ? el('ul', {}, ...r.takeaways.slice(0, 3).map(t => el('li', { text: t }))) : null));
  }
}

// ---------- benchmark report
function heatValue(r, metric) { return r.status === 'completed' ? r.metrics[metric] : undefined; }
function renderHeatmap() {
  const box = $('heatmap'); box.replaceChildren();
  if (!report) { box.append(el('p', { class: 'empty', text: 'Run a benchmark or pick a saved report.' })); return; }
  const metric = $('heatMetric').value, lowerBetter = metric === 'generation_seconds';
  const vals = report.results.map(r => heatValue(r, metric)).filter(Number.isFinite);
  const lo = Math.min(...vals), hi = Math.max(...vals), best = lowerBetter ? lo : hi;
  const modes = MODE_ORDER.filter(m => report.results.some(r => r.mode === m));
  const models = [...new Set(report.results.map(r => r.model))];
  box.style.gridTemplateColumns = `minmax(150px,1.3fr) repeat(${modes.length},minmax(90px,1fr))`;
  box.append(el('div', { class: 'head' }), ...modes.map(m => el('div', { class: 'head', text: label(m) })));
  for (const model of models) {
    box.append(el('div', { class: 'rowhead', text: modelName(model) }));
    for (const mode of modes) {
      const r = report.results.find(x => x.model === model && x.mode === mode), v = r && heatValue(r, metric);
      if (!Number.isFinite(v)) { box.append(el('div', { class: 'val off', title: r?.reason || '', text: r ? r.status : 'not run' })); continue; }
      let t = hi > lo ? (v - lo) / (hi - lo) : null; if (lowerBetter && t !== null) t = 1 - t;
      const ci = (r.ci || {})[metric], n = r.metrics[metric + '_n'];
      const band = ci ? (PCT.has(metric) ? `${pct(ci.lo)}–${pct(ci.hi)}` : `${ci.lo.toFixed(3)}–${ci.hi.toFixed(3)}`) : '';
      const cell = el('div', { class: 'val' + (vals.length > 1 && v === best && hi > lo ? ' best' : ''), title: `${modelName(model)} · ${label(mode)}: ${v}${ci ? ` (95% CI ${band})` : ''}` },
        metric === 'generation_seconds' ? `${v.toFixed(2)} s` : (PCT.has(metric) ? pct(v) : v.toFixed(3)), el('small', { text: (band ? band + ' · ' : '') + `n=${n ?? '?'}` }));
      // All-equal values get a neutral tone: colour must never imply a winner the numbers don't show.
      cell.style.background = t === null ? 'hsl(160,12%,84%)' : `hsl(${Math.round(10 + 130 * t)},55%,${Math.round(86 - 20 * t)}%)`; box.append(cell);
    }
  }
}
async function loadReport(id) {
  if (!id) return; report = await api('/api/report/' + id); renderHeatmap(); list('reportNotes', report.takeaways, report.status === 'running' ? 'Takeaways appear when the benchmark finishes.' : '');
  const tb = $('results'); tb.replaceChildren();
  for (const r of report.results) { const m = r.metrics || {}, ci = (r.ci || {}).final_answer_equiv;
    tb.append(el('tr', {}, el('td', { text: modelName(r.model) }), el('td', { text: label(r.mode) }), el('td', { text: r.status + (r.reason ? ': ' + r.reason : '') }),
      el('td', { class: 'num', text: pct(m.final_answer_equiv) }), el('td', { class: 'num', text: ci ? `${pct(ci.lo)}–${pct(ci.hi)}` : '—' }),
      ...[m.final_answer_exact, m.unit_ok, m.step_accuracy, m.question_satisfied].map(v => el('td', { class: 'num', text: pct(v) })),
      ...[m.token_f1, m.script_match, m.truncated, m.generation_seconds, m.peak_gpu_gib].map(v => el('td', { class: 'num', text: fmt(v) })))); }
  const cb = $('comparisons'); cb.replaceChildren();
  for (const c of report.comparisons || []) cb.append(el('tr', {}, el('td', { text: modelName(c.model) }), el('td', { text: `${label(c.from)} → ${label(c.to)}` }),
    el('td', { class: 'num', text: c.mean_diff == null ? '—' : (c.mean_diff >= 0 ? '+' : '') + c.mean_diff.toFixed(3) }),
    el('td', { class: 'num' + (c.lo != null && (c.lo > 0 || c.hi < 0) ? ' strong' : ''), text: c.lo == null ? '—' : `${c.lo.toFixed(3)} to ${c.hi.toFixed(3)}` }),
    el('td', { class: 'num', text: `${c.better} / ${c.worse} / ${c.tied}` }), el('td', { class: 'num', text: fmt(c.p_sign) })));
  if (!(report.comparisons || []).length) cb.append(el('tr', {}, el('td', { colspan: '6', class: 'empty', text: 'Comparisons need two modes of the same model in one report.' })));
  $('resumeReport').classList.toggle('hidden', !(report.resumable && report.status !== 'running' && report.status !== 'completed'));
  options('predSelect', report.results.filter(r => r.status === 'completed').map((r, i) => [String(report.results.indexOf(r)), `${modelName(r.model)} · ${label(r.mode)}`]), null); renderPredictions();
}
function renderPredictions() {
  const box = $('predictions'); box.replaceChildren(); const r = report && report.results[Number($('predSelect').value)];
  if (!r) return;
  for (const p of r.predictions.slice(0, 200)) {
    const bits = [p.id, p.script.replace(/_/g, ' '), `token F1 ${fmt(p.token_f1)}`];
    if (p.final_answer_equiv != null) bits.push(`final ${p.final_answer_equiv >= .5 ? 'correct' : 'wrong'}${p.final_match_method ? ' (' + p.final_match_method + ')' : ''}`);
    if (p.steps_checked) bits.push(`steps ${pct(p.step_accuracy)} of ${p.steps_checked}`);
    if (p.question_satisfied != null) bits.push(p.question_satisfied >= .5 ? 'satisfies question' : 'does not satisfy question');
    if (p.samples) bits.push(`vote ${p.vote ?? '—'} (${pct(p.sample_agreement)} agree)`);
    if (p.hit_output_limit) bits.push('truncated');
    box.append(el('div', { class: 'pred' }, el('div', { class: 'meta', text: bits.join(' · ') }),
      el('div', { class: 'grid' }, el('div', {}, el('b', { text: 'Question' }), render(el('div'), p.question)),
        el('div', {}, el('b', { text: 'Model answer' }), render(el('div'), p.answer || '(empty)'), p.first_step_error ? el('p', { class: 'hint', text: 'First failing step: ' + p.first_step_error }) : null),
        el('div', {}, el('b', { text: 'Reference' }), render(el('div'), p.reference + (p.final_reference ? `\n<final>${p.final_reference}</final>` : ''))))));
  }
}

// ---------- jobs
async function start(action, config) {
  const out = await api('/api/jobs', { action, config }); currentJob = out.id;
  notice(`${ACTION[action]} ${out.status === 'queued' ? 'queued' : 'started'}. Progress is shown under Jobs.`);
  if (action === 'chat' || action === 'compare') follow(out.id, action);
  await refresh(); poll();
}

// ---------- live answers (Server-Sent Events from the worker's stream file)
function follow(id, action) {
  if (live) live.close();
  const texts = {}, cards = {}, frame = { pending: false };
  if (action === 'chat') { $('answer').classList.remove('empty'); $('answer').textContent = 'Waiting for the model…'; }
  if (action === 'compare') { $('compareGrid').replaceChildren(); list('compareNotes', [], ''); }
  const paint = () => {
    frame.pending = false;
    for (const k of Object.keys(texts)) {
      if (action === 'chat') render($('answer'), texts[k]);
      else if (cards[k]) render(cards[k], texts[k]);
    }
  };
  live = new EventSource('/api/stream/' + id);
  live.onmessage = ev => {
    const e = JSON.parse(ev.data);
    if (e.start && action === 'compare') {
      const body = el('div', { class: 'text' });
      cards[e.k] = body; texts[e.k] = '';
      $('compareGrid').append(el('article', { class: 'streaming' }, el('h4', { text: e.label }), el('div', { class: 'meta', text: 'answering…' }), body));
    }
    if (e.t !== undefined) { texts[e.k] = (texts[e.k] || '') + e.t; if (!frame.pending) { frame.pending = true; requestAnimationFrame(paint); } }
  };
  live.addEventListener('end', () => { live.close(); live = null; });
  live.onerror = () => { if (live) { live.close(); live = null; } };
}
function renderQueue() {
  const box = $('queue'); box.replaceChildren();
  const ids = [...(S.running || []), ...(S.queued || [])];
  if (!ids.length) return;
  for (const id of ids) {
    const j = S.jobs.find(x => x.id === id) || { id, action: '?' };
    const where = j.status === 'queued' ? `queued, position ${j.queue_position ?? '?'}` : (j.slots && j.slots.length ? `running on ${j.slots.map(s => s === 'cpu' ? 'CPU' : 'GPU ' + s).join(', ')}` : 'running');
    box.append(el('div', { class: 'qitem' }, el('button', { type: 'button', class: 'ghost small', text: `${ACTION[j.action] || j.action}${typeof j.summary === 'string' && j.summary !== j.action ? ' · ' + j.summary : ''}`, onclick: () => { currentJob = id; poll(); } }),
      el('span', { text: where }), el('button', { type: 'button', class: 'danger small', text: 'Cancel', onclick: () => api('/api/cancel', { id }).then(() => { notice('Cancelling…'); refresh(); }).catch(e => notice(e.message, true)) })));
  }
}
async function poll() {
  if (!currentJob || pollBusy) return; pollBusy = true;
  try {
    const j = await api('/api/job/' + currentJob), running = j.status === 'running' || j.status === 'queued';
    $('jobStatus').textContent = `${ACTION[j.action] || j.action}: ${j.status}${j.status === 'queued' ? ` (position ${j.queue_position ?? '?'} in the queue)` : ''}${j.finished && j.started ? ` in ${Math.round(j.finished - j.started)} s` : ''}${j.cancel_forced ? ' (worker had to be stopped)' : ''}`;
    $('cancel').disabled = !running; $('jobLog').textContent = j.log || (running ? (j.status === 'queued' ? 'Waiting for a free slot…' : 'Starting…') : 'No log output.');
    $('jobLog').scrollTop = $('jobLog').scrollHeight;
    const pr = j.progress; progressBar('jobProgress', pr ? (pr.step ?? pr.done) : null, pr && pr.total);
    if (pr && pr.kind === 'benchmark') progressBar('benchProgress', pr.done, pr.total, `${pr.done} of ${pr.total} answers · now: ${pr.current}`); else progressBar('benchProgress');
    if (pr && pr.kind === 'training' && runDetail && runDetail.id === pr.id) await loadRun(pr.id);
    else if (pr && pr.kind === 'training' && (!runDetail || runDetail.id !== pr.id)) { await refresh(); $('runSelect').value = pr.id; await loadRun(pr.id); }
    if (!running) {
      currentJob = null; progressBar('jobProgress'); progressBar('benchProgress'); await refresh();
      const res = j.result || {};
      if (j.status !== 'completed') notice(`${ACTION[j.action]} ${j.status}: ${res.error || 'see the job log.'}`, true);
      else {
        notice(`${ACTION[j.action]} finished.`);
        if (j.action === 'chat') showAnswer(res);
        if (j.action === 'compare') showCompare(res);
        if (j.action === 'benchmark' || j.action === 'resume_benchmark') { $('reportSelect').value = res.id; await loadReport(res.id); }
        if (j.action === 'train' || j.action === 'resume_train') { $('runSelect').value = res.id; await loadRun(res.id); }
        if (j.action === 'train_all') notice(res.takeaways.join(' '));
        if (j.action === 'index') notice(`Index built with ${res.chunks} passages. RAG modes are now available.`);
      }
    }
  } catch (e) { notice(e.message, true); } finally { pollBusy = false; }
}

// ---------- wiring
function on(id, fn) { $(id).addEventListener('click', async () => { try { await fn(); } catch (e) { notice(e.message, true); } }); }
document.querySelectorAll('[data-tab]').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(t => t.classList.add('hidden')); $('tab-' + b.dataset.tab).classList.remove('hidden');
  document.querySelectorAll('[data-tab]').forEach(x => { x.classList.toggle('selected', x === b); x.setAttribute('aria-selected', String(x === b)); });
  if (b.dataset.tab === 'train') drawCurve();
}));
function applyTheme(dark) { document.body.classList.toggle('dark', dark); $('theme').textContent = dark ? 'Light theme' : 'Dark theme'; drawCurve(); if (report) renderHeatmap(); }
on('theme', () => { const d = !document.body.classList.contains('dark'); try { localStorage.setItem('bnqa-dark', d); } catch {} applyTheme(d); });
on('sample', async () => { const d = await api('/api/sample', {}); await refresh(); $('dataset').value = d.id; updateContext(); notice('Sample loaded. It is illustrative data, not your dataset.'); });
function renderMapping() {
  const box = $('mapping'); box.replaceChildren(); box.classList.toggle('hidden', !detected);
  if (!detected) return;
  box.append(el('p', { text: `${detected.rows} rows detected (${detected.format.replace('_', ' ')}). Check the mapping; change any field that is wrong.` }));
  const table = el('table'), tb = el('tbody');
  table.append(el('thead', {}, el('tr', {}, el('th', { text: 'Field' }), el('th', { text: 'Column in your file' }), el('th', { text: 'Why' }))), tb);
  for (const [role, name] of ROLES) {
    const sel = el('select', { 'data-role': role, 'aria-label': name });
    sel.append(el('option', { value: '', text: '— none —' }), ...detected.columns.map(c => el('option', { value: c, text: c })));
    sel.value = detected.mapping[role] || '';
    const conf = detected.confidence[role];
    tb.append(el('tr', { class: conf && conf < .6 ? 'uncertain' : '' }, el('td', { text: name + (role === 'question' || role === 'answer' ? ' *' : '') }), el('td', {}, sel),
      el('td', { class: 'hint', text: detected.reasons[role] + (conf && conf < 1 ? ` (confidence ${pct(conf)})` : '') })));
  }
  box.append(el('div', { class: 'tablewrap' }, table));
  const first = (detected.preview || [])[0];
  if (first) {
    const pv = el('div', { class: 'grid' }, el('div', {}, el('b', { text: 'First question' }), render(el('div'), first.Question_OCR || '')),
      el('div', {}, el('b', { text: 'Its answer' }), render(el('div'), (first.Answer_OCR || '') + (first.final_answer ? `\n<final>${first.final_answer}</final>` : ''))));
    box.append(el('details', { open: '' }, el('summary', { text: 'Preview of the aligned first row' }), pv));
  }
}
on('detect', async () => {
  const file = $('file').files[0]; if (!file) throw new Error('Choose a file first.'); if (file.size > 28 * 1024 * 1024) throw new Error('Files over 28 MB: use "python -m bnqa.cli prepare FILE" instead.');
  const bytes = new Uint8Array(await file.arrayBuffer()); let bin = ''; for (let i = 0; i < bytes.length; i += 8192) bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
  notice('Reading the file…');
  detected = await api('/api/inspect', { filename: file.name, base64: btoa(bin), sheet: $('sheet').value });
  renderMapping(); $('import').disabled = false; notice('Columns detected. Review the mapping, then import.');
});
$('file').addEventListener('change', () => { detected = null; renderMapping(); $('import').disabled = true; });
on('import', async () => {
  if (!detected) throw new Error('Detect the columns first.');
  const mapping = {}; document.querySelectorAll('#mapping select[data-role]').forEach(s => { mapping[s.dataset.role] = s.value; });
  if (!mapping.question || !mapping.answer) throw new Error('Choose the question and answer columns.');
  notice('Importing…');
  const d = await api('/api/import', { upload: detected.upload, mapping, sheet: $('sheet').value, seed: num('splitSeed'), latex: $('latex').value });
  await refresh(); $('dataset').value = d.id; updateContext(); notice(`Imported ${d.counts.train + d.counts.validation + d.counts.test} rows. Check the audit before training.`);
});
on('aligned', async () => {
  if (!ds()) throw new Error('Choose a dataset first.');
  const r = await fetch(`/api/dataset/${ds()}/aligned`); if (!r.ok) throw new Error('No aligned file for this dataset (imported before version 1.2).');
  download(await r.blob(), `${ds()}_aligned.json`);
});
on('resumeRun', () => start('resume_train', { run: runDetail.id, gpus: num('gpus') }));
on('resumeReport', () => start('resume_benchmark', { report: report.id, gpus: num('benchGpus') }));
on('combine', async () => {
  const ids = [...$('combineSelect').selectedOptions].map(o => o.value);
  const out = await api('/api/combine', { reports: ids }), box = $('combineOut');
  const table = el('table', {}, el('thead', {}, el('tr', {}, ...['Model', 'Mode', 'Mean', 'SD', 'Reports', 'Values'].map(t => el('th', { text: t })))),
    el('tbody', {}, ...out.rows.map(r => el('tr', {}, el('td', { text: modelName(r.model) }), el('td', { text: label(r.mode) }), el('td', { class: 'num', text: fmt(r.mean) }),
      el('td', { class: 'num', text: fmt(r.sd) }), el('td', { class: 'num', text: String(r.n) }), el('td', { text: r.values.map(v => v.toFixed(3)).join(', ') })))));
  box.replaceChildren(el('p', { class: 'hint', text: `Metric: ${out.metric}. Reports: ${out.reports.map(r => `${r.dataset} (seed ${r.dataset_seed ?? '?'}, n=${r.questions})`).join('; ')}` }),
    el('div', { class: 'tablewrap' }, table), el('ul', { class: 'notes' }, ...out.takeaways.map(t => el('li', { text: t }))));
});
on('build', () => start('index', { ...settings(), method: $('method').value }));
on('trainOne', () => start('train', trainConfig()));
on('trainAll', () => start('train_all', trainConfig()));
on('ask', () => { const s = settings(); return start('chat', { ...s, model: $('model').value, mode: $('mode').value, adapter: $('adapter').value || null, question: $('question').value }); });
on('compareRun', () => { if (!askSel.size) throw new Error('Select at least one model and mode in the grid.'); return start('compare', { ...settings(), question: $('question').value, combos: combos(askSel) }); });
on('benchmark', () => { if (!benchSel.size) throw new Error('Select at least one model and mode in the grid.'); return start('benchmark', { ...settings(), combos: combos(benchSel), limit: num('testLimit'), samples: num('samples'), gpus: num('benchGpus') }); });
on('cancel', async () => { if (currentJob) { await api('/api/cancel', { id: currentJob }); notice('Cancelling…'); } });
on('unload', async () => { await api('/api/unload', {}); await refresh(); notice('Model memory freed.'); });
on('exportAnswer', () => { if (!lastAnswer) throw new Error('Get an answer first.'); download(new Blob([JSON.stringify(lastAnswer, null, 2)], { type: 'application/json' }), 'answer.json'); });
document.querySelectorAll('[data-export]').forEach(b => b.addEventListener('click', async () => {
  try { if (!report) throw new Error('Pick a finished report first.'); const f = b.dataset.export; const r = await fetch(`/api/report/${report.id}?format=${f}&download=1`); if (!r.ok) throw new Error('Export unavailable for this report.'); download(await r.blob(), `${report.id}.${f}`); } catch (e) { notice(e.message, true); }
}));
$('dataset').addEventListener('change', () => { runDetail = null; report = null; updateContext(); });
$('index').addEventListener('change', () => { renderMatrix('askMatrix', askSel); renderMatrix('benchMatrix', benchSel); });
$('model').addEventListener('change', () => { updateContext(); $('askHint').textContent = memoryHint($('model').value); });
$('trainModel').addEventListener('change', () => { $('modelHint').textContent = memoryHint($('trainModel').value); });
$('runSelect').addEventListener('change', () => loadRun($('runSelect').value).catch(e => notice(e.message, true)));
$('reportSelect').addEventListener('change', () => loadReport($('reportSelect').value).catch(e => notice(e.message, true)));
$('heatMetric').addEventListener('change', renderHeatmap);
$('predSelect').addEventListener('change', renderPredictions);
$('jobSelect').addEventListener('change', () => { if ($('jobSelect').value) { currentJob = $('jobSelect').value; poll(); } });
let dark = false; try { dark = localStorage.getItem('bnqa-dark') === 'true'; } catch {}
refresh().then(() => { applyTheme(dark); askSel.add('qwen3_06b|raw'); renderMatrix('askMatrix', askSel); poll(); }).catch(e => notice('Backend unavailable: ' + e.message, true));
setInterval(() => { if (currentJob) poll(); }, 1500);
setInterval(() => { if (S && ((S.running || []).length || (S.queued || []).length)) refresh().catch(() => {}); }, 5000);
