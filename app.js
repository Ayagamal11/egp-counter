'use strict';
{
// Model classes (order must match training) and their face values.
const CLASSES = [
  { id: '1',     v: 1,   name: 'جنيه',      color: '#b08d57' },
  { id: '5',     v: 5,   name: '٥ جنيه',    color: '#c98a2c' },
  { id: '10',    v: 10,  name: '١٠ جنيه',   color: '#d4506a' },
  { id: '10n',   v: 10,  name: '١٠ جنيه',   color: '#e0702a' },
  { id: '20',    v: 20,  name: '٢٠ جنيه',   color: '#3a9a5b' },
  { id: '20n',   v: 20,  name: '٢٠ جنيه',   color: '#6c8f3a' },
  { id: '50',    v: 50,  name: '٥٠ جنيه',   color: '#a0522d' },
  { id: '100',   v: 100, name: '١٠٠ جنيه',  color: '#2f7fb5' },
  { id: '200',   v: 200, name: '٢٠٠ جنيه',  color: '#7a8a2a' },
];
// What the user sees: one row per face value.
const VALUES = [200, 100, 50, 20, 10, 5, 1];
const VNAME = { 200: '٢٠٠ جنيه', 100: '١٠٠ جنيه', 50: '٥٠ جنيه', 20: '٢٠ جنيه', 10: '١٠ جنيه', 5: '٥ جنيه', 1: 'جنيه' };
const VCOLOR = {}; CLASSES.forEach(c => { VCOLOR[c.v] = VCOLOR[c.v] || c.color; });

const $ = id => document.getElementById(id);
const fmt = n => Number(n).toLocaleString('ar-EG');
const video = $('video'), still = $('still'), overlay = $('overlay'), ctx = overlay.getContext('2d');

let session = null, S = 640, inputName = 'images';
let live = true, stream = null, busy = false;
let confTh = 0.45;
let lastDets = [], history = [], frozenCounts = null;
let tally = [];
try { tally = JSON.parse(localStorage.getItem('egp-tally') || '[]'); if (!Array.isArray(tally)) tally = []; } catch (e) { tally = []; }
try { const c = Number(localStorage.getItem('egp-conf')); if (c >= 20 && c <= 80) { confTh = c / 100; $('conf').value = c; $('confOut').textContent = c + '%'; } } catch (e) {}

const work = document.createElement('canvas'); work.width = work.height = S;
const wctx = work.getContext('2d', { willReadFrequently: true });

function msg(t) { $('camMsg').textContent = t || ''; }

async function loadModel() {
  try {
    const meta = await (await fetch('model/meta.json')).json();
    S = meta.size || 640; work.width = work.height = S;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
    session = await ort.InferenceSession.create('model/model.onnx', { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    inputName = session.inputNames[0];
    msg('');
    $('freeze').disabled = false;
  } catch (e) {
    msg('مقدرتش أحمّل الموديل: ' + (e && e.message || e));
  }
}

// Letterbox the source into an S×S tensor. Returns scale/pad to map back.
function prep(src, sw, sh) {
  const r = Math.min(S / sw, S / sh), nw = Math.round(sw * r), nh = Math.round(sh * r);
  const px = (S - nw) >> 1, py = (S - nh) >> 1;
  wctx.fillStyle = '#727272'; wctx.fillRect(0, 0, S, S);
  wctx.drawImage(src, 0, 0, sw, sh, px, py, nw, nh);
  const d = wctx.getImageData(0, 0, S, S).data, n = S * S, f = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) { f[i] = d[j] / 255; f[i + n] = d[j + 1] / 255; f[i + 2 * n] = d[j + 2] / 255; }
  return { t: new ort.Tensor('float32', f, [1, 3, S, S]), r, px, py };
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - i + 1e-6);
}

// Output: [1, 4+nc, N] (cx, cy, w, h, class scores...).
function post(out, m, sw, sh) {
  const [, ch, N] = out.dims, d = out.data, nc = ch - 4, boxes = [];
  for (let k = 0; k < N; k++) {
    let best = 0, bc = -1;
    for (let c = 0; c < nc; c++) { const s = d[(4 + c) * N + k]; if (s > best) { best = s; bc = c; } }
    if (best < confTh) continue;
    const cx = d[k], cy = d[N + k], w = d[2 * N + k], h = d[3 * N + k];
    boxes.push({
      x1: Math.max(0, (cx - w / 2 - m.px) / m.r), y1: Math.max(0, (cy - h / 2 - m.py) / m.r),
      x2: Math.min(sw, (cx + w / 2 - m.px) / m.r), y2: Math.min(sh, (cy + h / 2 - m.py) / m.r),
      s: best, c: bc,
    });
  }
  boxes.sort((a, b) => b.s - a.s);
  const keep = [];
  // class-agnostic NMS: one physical note = one box
  for (const b of boxes) if (keep.every(k => iou(k, b) < 0.5)) keep.push(b);
  return keep;
}

async function detect(src, sw, sh) {
  const m = prep(src, sw, sh);
  const res = await session.run({ [inputName]: m.t });
  return post(res[session.outputNames[0]], m, sw, sh);
}

function countsOf(dets) {
  const c = {}; VALUES.forEach(v => c[v] = 0);
  dets.forEach(d => { c[CLASSES[d.c].v]++; });
  return c;
}

function draw(dets, sw, sh) {
  const el = live ? video : still;
  const W = el.clientWidth, H = el.clientHeight, dpr = window.devicePixelRatio || 1;
  if (overlay.width !== Math.round(W * dpr) || overlay.height !== Math.round(H * dpr)) { overlay.width = Math.round(W * dpr); overlay.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  if (!sw) return;
  const r = Math.min(W / sw, H / sh), ox = (W - sw * r) / 2, oy = (H - sh * r) / 2;
  ctx.lineWidth = 3; ctx.font = 'bold 15px -apple-system, Tahoma, sans-serif'; ctx.textBaseline = 'middle';
  ctx.direction = 'ltr'; ctx.textAlign = 'center';
  for (const d of dets) {
    const c = CLASSES[d.c], x = ox + d.x1 * r, y = oy + d.y1 * r, w = (d.x2 - d.x1) * r, h = (d.y2 - d.y1) * r;
    ctx.strokeStyle = c.color; ctx.strokeRect(x, y, w, h);
    // the value in a badge at the centre of the note
    const label = String(c.v), cx = x + w / 2, cy = y + h / 2, bw = ctx.measureText(label).width + 14;
    ctx.fillStyle = c.color; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(cx - bw / 2, cy - 12, bw, 24, 12) : ctx.rect(cx - bw / 2, cy - 12, bw, 24); ctx.fill();
    ctx.fillStyle = '#fff'; ctx.fillText(label, cx, cy + 1);
  }
}

function render(counts) {
  let sum = 0, n = 0;
  const shown = VALUES.filter(v => counts[v] > 0 || (frozenCounts && v in frozenCounts && frozenCounts[v] > 0));
  $('rows').innerHTML = shown.map(v => {
    const c = counts[v]; sum += c * v; n += c;
    const ctl = frozenCounts
      ? `<button data-v="${v}" data-d="-1" aria-label="أقل">−</button><output>${fmt(c)}</output><button data-v="${v}" data-d="1" aria-label="أكتر">+</button>`
      : `<output>${fmt(c)}</output>`;
    return `<li><div class="den"><i style="background:${VCOLOR[v]}"></i>${VNAME[v]}</div><div class="sub">${fmt(c)} × ${fmt(v)} = ${fmt(c * v)} ج</div><div class="qty">${ctl}</div></li>`;
  }).join('');
  $('sum').textContent = fmt(sum);
  $('cnt').textContent = fmt(n) + ' ورقة';
  $('push').disabled = !(frozenCounts && sum > 0);
  if (frozenCounts) {
    $('rows').insertAdjacentHTML('beforeend', `<li><div class="den">أضف فئة</div><div></div><div class="qty"><select id="addV" aria-label="الفئة">${VALUES.map(v => `<option value="${v}">${VNAME[v]}</option>`).join('')}</select><button id="addBtn" aria-label="أضف">+</button></div></li>`);
  }
}
function curSum(c) { return VALUES.reduce((a, v) => a + (c[v] || 0) * v, 0); }

// Median over the last frames keeps the live number from flickering.
function stable(counts) {
  history.push(counts); if (history.length > 7) history.shift();
  const out = {};
  VALUES.forEach(v => { const a = history.map(h => h[v]).sort((x, y) => x - y); out[v] = a[a.length >> 1]; });
  return out;
}

let stackOn = false;
async function loop() {
  if (!live || !session || stackOn) return;
  if (!busy && video.readyState >= 2 && video.videoWidth) {
    busy = true;
    try {
      const dets = await detect(video, video.videoWidth, video.videoHeight);
      if (live) { lastDets = dets; draw(dets, video.videoWidth, video.videoHeight); render(stable(countsOf(dets))); }
    } catch (e) { msg('خطأ: ' + (e && e.message || e)); }
    busy = false;
  }
  requestAnimationFrame(loop);
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { msg('الكاميرا مش متاحة هنا. استخدم «صورة من الجاليري».'); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false });
    video.srcObject = stream; await video.play();
    $('startCam').hidden = true;
    if (session) msg('');
    loop();
  } catch (e) {
    msg('محتاج إذن الكاميرا. دوس «شغّل الكاميرا» أو اسمح بيها من الإعدادات.');
    $('startCam').hidden = false;
  }
}

function setFrozen(counts, label) {
  live = false; history = [];
  frozenCounts = counts;
  $('modeLabel').textContent = label;
  $('freeze').hidden = true; $('resume').hidden = false;
  video.hidden = true; still.hidden = false;
  render(frozenCounts);
}

async function freeze() {
  if (!session || !video.videoWidth) return;
  const c = document.createElement('canvas'); c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext('2d').drawImage(video, 0, 0);
  still.src = c.toDataURL('image/jpeg', 0.9);
  await still.decode().catch(() => {});
  const dets = await detect(c, c.width, c.height);
  setFrozen(countsOf(dets), 'صورة مثبّتة، صحّح لو لزم');
  draw(dets, c.width, c.height);
  speakTotal(true);
}

function resume() {
  live = true; frozenCounts = null; history = [];
  $('modeLabel').textContent = 'مباشر من الكاميرا';
  $('freeze').hidden = false; $('resume').hidden = true;
  still.hidden = true; video.hidden = false;
  if (still.src.startsWith('blob:')) URL.revokeObjectURL(still.src);
  render(countsOf([]));
  if (stream) loop(); else startCamera();
}

async function fromFile(f) {
  if (!f || !session) return;
  const url = URL.createObjectURL(f);
  still.src = url;
  try { await still.decode(); } catch (e) { msg('مقدرتش أفتح الصورة دي.'); return; }
  const sw = still.naturalWidth, sh = still.naturalHeight;
  const c = document.createElement('canvas'); c.width = sw; c.height = sh; c.getContext('2d').drawImage(still, 0, 0);
  const dets = await detect(c, sw, sh);
  setFrozen(countsOf(dets), 'صورة من الجاليري، صحّح لو لزم');
  draw(dets, sw, sh);
}

function renderTally() {
  const t = tally.reduce((a, x) => a + x.sum, 0);
  $('tsum').textContent = fmt(t);
  $('hist').innerHTML = tally.map(x => `<li>${fmt(x.sum)} جنيه — ${x.desc}</li>`).join('');
  try { localStorage.setItem('egp-tally', JSON.stringify(tally)); } catch (e) {}
}

function speakTotal(quiet) {
  if (!('speechSynthesis' in window)) return;
  const c = frozenCounts || stable(countsOf(lastDets));
  const s = curSum(c);
  if (quiet && !s) return;
  const u = new SpeechSynthesisUtterance(s ? `الإجمالي ${s} جنيه` : 'مفيش فلوس ظاهرة');
  u.lang = 'ar-EG'; speechSynthesis.cancel(); speechSynthesis.speak(u);
}

// ---------- Bundle (stack) mode ----------
const sc = $('stackCanvas'), sctx = sc.getContext('2d');
const st = { img: null, G: null, p0: null, p1: null, marks: [], range: null, drag: null };
$('sden').innerHTML = VALUES.map(v => `<option value="${v}">${VNAME[v]}</option>`).join('');
$('sden').value = '100';

function setTab(stack) {
  stackOn = stack;
  $('tabSpread').setAttribute('aria-selected', String(!stack));
  $('tabStack').setAttribute('aria-selected', String(stack));
  $('spreadMode').hidden = stack; $('stackMode').hidden = !stack;
  if (stack) drawStack(); else if (live && stream) loop();
}
$('tabSpread').addEventListener('click', () => setTab(false));
$('tabStack').addEventListener('click', () => setTab(true));

function viewScale() { return st.img ? sc.clientWidth / st.img.naturalWidth : 1; }
function drawStack() {
  if (!st.img) { sc.width = sc.clientWidth || 300; sc.height = 200; sctx.clearRect(0, 0, sc.width, sc.height); return; }
  const dpr = window.devicePixelRatio || 1, W = sc.clientWidth, H = W * st.img.naturalHeight / st.img.naturalWidth;
  sc.style.height = H + 'px'; sc.width = Math.round(W * dpr); sc.height = Math.round(H * dpr);
  sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  sctx.drawImage(st.img, 0, 0, W, H);
  if (!st.p0 || !st.p1) return;
  const k = viewScale(), a = { x: st.p0.x * k, y: st.p0.y * k }, b = { x: st.p1.x * k, y: st.p1.y * k };
  sctx.strokeStyle = 'rgba(217,165,33,.9)'; sctx.lineWidth = 2;
  sctx.beginPath(); sctx.moveTo(a.x, a.y); sctx.lineTo(b.x, b.y); sctx.stroke();
  const L = Math.hypot(b.x - a.x, b.y - a.y), nx = -(b.y - a.y) / L, ny = (b.x - a.x) / L;
  sctx.fillStyle = '#e3262f'; sctx.strokeStyle = '#e3262f'; sctx.lineWidth = 1.5;
  for (const t of st.marks) {
    const x = a.x + (b.x - a.x) * t, y = a.y + (b.y - a.y) * t;
    sctx.beginPath(); sctx.moveTo(x - nx * 9, y - ny * 9); sctx.lineTo(x + nx * 9, y + ny * 9); sctx.stroke();
  }
}
// Magnified strip along the line: the line runs left→right, 3× bigger, for precise taps.
const strip = $('strip'), stx = strip.getContext('2d'), MAG = 3, HALF = 22;
function stripGeom() {
  const dx = st.p1.x - st.p0.x, dy = st.p1.y - st.p0.y, L = Math.hypot(dx, dy);
  return { L, ux: dx / L, uy: dy / L };
}
function drawStrip() {
  const wrap = $('stripWrap');
  if (!st.img || !st.p0 || !st.p1 || st.drag) { wrap.hidden = true; return; }
  const { L, ux, uy } = stripGeom(), nx = -uy, ny = ux, dpr = window.devicePixelRatio || 1;
  const W = Math.round(L * MAG + 40), H = HALF * 2 * MAG;
  wrap.hidden = false;
  strip.style.width = W + 'px'; strip.style.height = H + 'px'; strip.width = Math.round(W * dpr); strip.height = Math.round(H * dpr);
  const e = 20 - MAG * (st.p0.x * ux + st.p0.y * uy), f = H / 2 - MAG * (st.p0.x * nx + st.p0.y * ny);
  stx.setTransform(dpr * MAG * ux, dpr * MAG * nx, dpr * MAG * uy, dpr * MAG * ny, dpr * e, dpr * f);
  stx.drawImage(st.img, 0, 0);
  stx.setTransform(dpr, 0, 0, dpr, 0, 0);
  stx.strokeStyle = '#ff2b36'; stx.fillStyle = '#fff'; stx.lineWidth = 2; stx.font = 'bold 12px -apple-system, Tahoma, sans-serif'; stx.textAlign = 'center'; stx.direction = 'ltr';
  st.marks.forEach((t, i) => {
    const x = 20 + t * L * MAG;
    stx.beginPath(); stx.moveTo(x, 0); stx.lineTo(x, 14); stx.moveTo(x, H - 14); stx.lineTo(x, H); stx.stroke();
    if ((i + 1) % 10 === 0) { stx.fillStyle = '#ff2b36'; stx.fillRect(x - 13, H / 2 - 9, 26, 18); stx.fillStyle = '#fff'; stx.fillText(String(i + 1), x, H / 2 + 4); }
  });
}
strip.addEventListener('click', e => {
  if (!st.p0) return;
  const r = strip.getBoundingClientRect(), { L } = stripGeom();
  const t = (e.clientX - r.left - 20) / (L * MAG);
  if (t < -0.02 || t > 1.02) return;
  let bi = -1, bd = 1e9; st.marks.forEach((m, i) => { const d = Math.abs(m - t) * L * MAG; if (d < bd) { bd = d; bi = i; } });
  if (bi >= 0 && bd < 7) st.marks.splice(bi, 1); else { st.marks.push(Math.min(1, Math.max(0, t))); st.marks.sort((x, y) => x - y); }
  updateStack();
});

function updateStack() {
  const n = st.marks.length, v = Number($('sden').value);
  $('scnt').textContent = fmt(n); $('ssum').textContent = fmt(n * v);
  $('spush').disabled = n === 0;
  $('srange').textContent = st.range ? `الخطوط المجاورة عدّت بين ${fmt(st.range[0])} و${fmt(st.range[1])} ورقة. لو الفرق كبير صوّر من أقرب وفي نور أحسن. راجع الشريط المكبّر تحت الصورة: كل شرطة حمرا = ورقة.` : '';
  drawStack(); drawStrip();
}
async function loadStack(f) {
  if (!f) return;
  const img = new Image(); img.src = URL.createObjectURL(f);
  try { await img.decode(); } catch (e) { $('stackMsg').textContent = 'مقدرتش أفتح الصورة دي.'; return; }
  if (st.img) URL.revokeObjectURL(st.img.src);
  st.img = img; st.G = StackCounter.grayOf(img); st.p0 = st.p1 = null; st.marks = []; st.range = null;
  $('stackMsg').textContent = 'اسحب خط على جنب الرزمة من أول ورقة لآخر ورقة';
  updateStack();
  if (session) { // read the denomination from the top note
    try {
      const dets = await detect(img, img.naturalWidth, img.naturalHeight);
      if (dets.length) { $('sden').value = String(CLASSES[dets[0].c].v); updateStack(); }
    } catch (e) {}
  }
}
function evPt(e) { const r = sc.getBoundingClientRect(), k = viewScale(); return { x: (e.clientX - r.left) / k, y: (e.clientY - r.top) / k, sx: e.clientX - r.left, sy: e.clientY - r.top }; }
sc.addEventListener('pointerdown', e => { if (!st.img) return; sc.setPointerCapture(e.pointerId); st.drag = { start: evPt(e), moved: false }; });
sc.addEventListener('pointermove', e => {
  if (!st.drag) return;
  const p = evPt(e), s = st.drag.start;
  if (!st.drag.moved && Math.hypot(p.sx - s.sx, p.sy - s.sy) < 10) return;
  st.drag.moved = true; st.p0 = { x: s.x, y: s.y }; st.p1 = { x: p.x, y: p.y }; st.marks = []; st.range = null; drawStack();
});
sc.addEventListener('pointerup', e => {
  if (!st.drag) return;
  const moved = st.drag.moved, p = evPt(e); st.drag = null;
  if (moved) {
    const r = StackCounter.count(st.G, st.p0, st.p1);
    if (r) { st.marks = r.marks; st.range = [r.low, r.high]; $('stackMsg').textContent = ''; }
    updateStack(); return;
  }
  if (!st.p0) return;
  // tap: remove the nearest mark, or add one on the line
  const k = viewScale(), ax = st.p0.x * k, ay = st.p0.y * k, bx = st.p1.x * k, by = st.p1.y * k;
  const L2 = (bx - ax) ** 2 + (by - ay) ** 2, t = ((p.sx - ax) * (bx - ax) + (p.sy - ay) * (by - ay)) / L2;
  const dist = Math.abs((p.sx - ax) * (by - ay) - (p.sy - ay) * (bx - ax)) / Math.sqrt(L2);
  if (t < 0 || t > 1 || dist > 28) return;
  const L = Math.sqrt(L2);
  let bi = -1, bd = 1e9; st.marks.forEach((m, i) => { const d = Math.abs(m - t) * L; if (d < bd) { bd = d; bi = i; } });
  if (bi >= 0 && bd < 5) st.marks.splice(bi, 1); else { st.marks.push(t); st.marks.sort((x, y) => x - y); }
  updateStack();
});
$('sminus').addEventListener('click', () => { st.marks.pop(); updateStack(); });
$('splus').addEventListener('click', () => { if (st.p0) { st.marks.push(1); updateStack(); } });
$('sden').addEventListener('change', updateStack);
$('stackCamIn').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; loadStack(f); });
$('stackFile').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; loadStack(f); });
$('spush').addEventListener('click', () => {
  const n = st.marks.length, v = Number($('sden').value); if (!n) return;
  tally.push({ sum: n * v, desc: `رزمة: ${fmt(n)} × ${VNAME[v]}` }); renderTally();
  st.p0 = st.p1 = null; st.marks = []; st.range = null; updateStack();
});
addEventListener('resize', drawStack);

// Events
$('freeze').addEventListener('click', freeze);
$('resume').addEventListener('click', resume);
$('startCam').addEventListener('click', startCamera);
$('speak').addEventListener('click', () => speakTotal(false));
$('file').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; fromFile(f); });
$('rows').addEventListener('click', e => {
  if (!frozenCounts) return;
  const b = e.target.closest('button'); if (!b) return;
  if (b.id === 'addBtn') { const v = Number($('addV').value); frozenCounts[v] = (frozenCounts[v] || 0) + 1; }
  else if (b.dataset.v) { const v = Number(b.dataset.v); frozenCounts[v] = Math.max(0, (frozenCounts[v] || 0) + Number(b.dataset.d)); }
  render(frozenCounts);
});
$('push').addEventListener('click', () => {
  if (!frozenCounts) return;
  const s = curSum(frozenCounts); if (!s) return;
  const desc = VALUES.filter(v => frozenCounts[v] > 0).map(v => `${fmt(frozenCounts[v])} × ${VNAME[v]}`).join('، ');
  tally.push({ sum: s, desc }); renderTally(); resume();
});
$('undo').addEventListener('click', () => { tally.pop(); renderTally(); });
$('clear').addEventListener('click', () => { tally = []; renderTally(); });
$('conf').addEventListener('input', e => {
  confTh = Number(e.target.value) / 100; $('confOut').textContent = e.target.value + '%';
  try { localStorage.setItem('egp-conf', e.target.value); } catch (er) {}
});
addEventListener('resize', () => draw([], 0, 0));
addEventListener('online', () => $('net').textContent = 'جاهز أوفلاين');
document.addEventListener('visibilitychange', () => { if (!document.hidden && live && stream) loop(); });

if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => { $('net').textContent = 'أونلاين بس'; });

render(countsOf([])); renderTally();
loadModel().then(() => { if (stream) loop(); });
startCamera();
}
