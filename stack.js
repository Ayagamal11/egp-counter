'use strict';
// Bundle mode: count note edges along a line the user drags across the side of a stack.
window.StackCounter = (() => {
  function grayOf(img, maxSide = 2400) {
    const r = Math.min(1, maxSide / Math.max(img.naturalWidth || img.width, img.naturalHeight || img.height));
    const w = Math.round((img.naturalWidth || img.width) * r), h = Math.round((img.naturalHeight || img.height) * r);
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(img, 0, 0, w, h);
    const d = x.getImageData(0, 0, w, h).data, g = new Float32Array(w * h);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];
    return { g, w, h, scale: r };
  }
  function at(G, x, y) {
    const { g, w, h } = G;
    if (x < 0 || y < 0 || x >= w - 1 || y >= h - 1) return g[Math.min(h - 1, Math.max(0, y | 0)) * w + Math.min(w - 1, Math.max(0, x | 0))];
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
    return g[i] * (1 - fx) * (1 - fy) + g[i + 1] * fx * (1 - fy) + g[i + w] * (1 - fx) * fy + g[i + w + 1] * fx * fy;
  }
  // Half-pixel steps along the line, averaged over a short band across it.
  function profile(G, p0, p1, off, band) {
    const dx = p1.x - p0.x, dy = p1.y - p0.y, L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L, nx = -uy, ny = ux;
    const n = Math.floor(L * 2), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const t = i / 2; let s = 0;
      for (let k = -band; k <= band; k++) s += at(G, p0.x + ux * t + nx * (off + k), p0.y + uy * t + ny * (off + k));
      out[i] = s / (2 * band + 1);
    }
    return out;
  }
  function smooth(x, s) {
    const r = Math.ceil(3 * s), k = []; let ks = 0;
    for (let i = -r; i <= r; i++) { const v = Math.exp(-i * i / (2 * s * s)); k.push(v); ks += v; }
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) { let a = 0; for (let j = -r; j <= r; j++) a += x[Math.min(x.length - 1, Math.max(0, i + j))] * k[j + r]; out[i] = a / ks; }
    return out;
  }
  function bandpass(prof, s1, s2) {
    const a = smooth(prof, s1), b = smooth(prof, s2), hp = new Float32Array(prof.length);
    let m = 0; for (let i = 0; i < hp.length; i++) { hp[i] = a[i] - b[i]; m += hp[i]; } m /= hp.length;
    let sd = 0; for (let i = 0; i < hp.length; i++) { hp[i] -= m; sd += hp[i] * hp[i]; }
    return { hp, sd: Math.sqrt(sd / hp.length) || 1 };
  }
  // Typical sheet spacing (in samples): strongest spectral peak, weighted toward short periods.
  function spectral(hp) {
    let best = 0, T = 8;
    for (let t = 6; t <= Math.min(200, hp.length / 3); t += 0.5) {
      const w = 2 * Math.PI / t; let re = 0, im = 0;
      for (let i = 0; i < hp.length; i++) { re += hp[i] * Math.cos(w * i); im += hp[i] * Math.sin(w * i); }
      const s = (re * re + im * im) / t; if (s > best) { best = s; T = t; }
    }
    return T;
  }
  function period(hp) {
    return spectral(hp);
  }
  function edges(prof) {
    const T = period(bandpass(prof, 1, 60).hp);
    const { hp, sd } = bandpass(prof, Math.max(0.8, T * 0.12), Math.max(6, T * 1.2));
    const mind = Math.max(2, Math.round(T * 0.5)), thr = 0.1 * sd, mins = [];
    for (let i = 1; i < hp.length - 1; i++) if (hp[i] < hp[i - 1] && hp[i] <= hp[i + 1] && hp[i] < -thr) mins.push(i);
    mins.sort((p, q) => hp[p] - hp[q]);
    let kept = [];
    for (const i of mins) if (kept.every(j => Math.abs(i - j) >= mind)) kept.push(i);
    kept.sort((p, q) => p - q);
    // fill gaps where an edge was missed (spacing well above the typical sheet)
    const full = [];
    for (let k = 0; k < kept.length; k++) {
      if (k) { const gap = kept[k] - kept[k - 1], m = Math.round(gap / T) - 1; if (gap > 1.6 * T) for (let j = 1; j <= m; j++) full.push(kept[k - 1] + gap * j / (m + 1)); }
      full.push(kept[k]);
    }
    return full.map(i => i / 2); // in pixels along the line
  }
  // p0/p1 in original-image pixels. Returns positions (0..1 along the line) and the spread of counts.
  function count(G, p0, p1) {
    const s = G.scale, a = { x: p0.x * s, y: p0.y * s }, b = { x: p1.x * s, y: p1.y * s };
    const L = Math.hypot(b.x - a.x, b.y - a.y);
    if (L < 20) return null;
    const step = Math.max(3, Math.min(25, L * 0.03)), runs = [];
    for (let k = -3; k <= 3; k++) { const e = edges(profile(G, a, b, k * step, 2)); runs.push(e); }
    const sorted = runs.map(r => r.length).sort((x, y) => x - y);
    const med = sorted[3];
    const best = runs.find(r => r.length === med);
    return { marks: best.map(t => t / L), count: med, low: sorted[1], high: sorted[5] };
  }
  return { grayOf, count };
})();
