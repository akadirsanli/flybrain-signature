// The sensory front end: a 96x32 ink window -> 56 fixed channels.
// A port of tools/features.py; test/test_sensor.py checks the two agree.
// Nothing here is learned. No label is ever used.

export const N_CHANNELS = 56, CW = 96, CH = 32;

function percentile(sorted, p) {
  const i = (sorted.length - 1) * p / 100, lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

// uint8 window (row major, CH*CW) -> ink in [0,1], contrast normalised
export function ink(px) {
  const n = px.length, v = new Float32Array(n);
  for (let i = 0; i < n; i++) v[i] = 1 - px[i] / 255;
  const s = Float32Array.from(v).sort();
  const lo = percentile(s, 20), hi = percentile(s, 99), d = Math.max(hi - lo, 1e-3);
  for (let i = 0; i < n; i++) v[i] = Math.min(1, Math.max(0, (v[i] - lo) / d));
  return v;
}

export function features(px, out) {
  const f = out || new Float32Array(N_CHANNELS);
  f.fill(0);
  const v = ink(px);
  // ---- bounding box of the ink
  const col = new Float32Array(CW), row = new Float32Array(CH);
  for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
    const t = v[y * CW + x]; col[x] += t; row[y] += t;
  }
  let cmax = 0, rmax = 0;
  for (let x = 0; x < CW; x++) cmax = Math.max(cmax, col[x]);
  for (let y = 0; y < CH; y++) rmax = Math.max(rmax, row[y]);
  let c0 = -1, c1 = -1, r0 = -1, r1 = -1;
  for (let x = 0; x < CW; x++) if (col[x] > 0.25 * cmax + 1e-9) { if (c0 < 0) c0 = x; c1 = x + 1; }
  for (let y = 0; y < CH; y++) if (row[y] > 0.25 * rmax + 1e-9) { if (r0 < 0) r0 = y; r1 = y + 1; }
  if (c0 < 0 || c1 - c0 < 2 || r0 < 0 || r1 - r0 < 2) { r0 = 0; r1 = CH; c0 = 0; c1 = CW; }
  const bw = c1 - c0, bh = r1 - r0, scale = 32 / Math.sqrt(bw * bh);

  // ---- gradients inside the ink box
  const mag = new Float32Array(bw * bh), ang = new Float32Array(bw * bh);
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    const gx = (x > 0 && x < bw - 1) ? v[(r0 + y) * CW + c0 + x + 1] - v[(r0 + y) * CW + c0 + x - 1] : 0;
    const gy = (y > 0 && y < bh - 1) ? v[(r0 + y + 1) * CW + c0 + x] - v[(r0 + y - 1) * CW + c0 + x] : 0;
    const i = y * bw + x;
    mag[i] = Math.hypot(gx, gy);
    let a = Math.atan2(gy, gx) % Math.PI; if (a < 0) a += Math.PI;
    ang[i] = a;
  }
  // 0..15 oriented edge energy, 4 orientations x 4 zones of the ink box
  for (let k = 0; k < 4; k++) {
    const a = k * Math.PI / 4;
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
      const i = y * bw + x, w = Math.max(Math.cos(2 * (ang[i] - a)), 0) * mag[i];
      f[k * 4 + ((y * 2 / bh) | 0) * 2 + ((x * 2 / bw) | 0)] += w * scale;
    }
  }
  // 16..23 ink density, 2 rows x 4 columns of the ink box
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++)
    f[16 + ((y * 2 / bh) | 0) * 4 + ((x * 4 / bw) | 0)] += v[(r0 + y) * CW + c0 + x] * scale;
  // 24..31 orientation histogram of the whole ink box
  for (let k = 0; k < 8; k++) {
    const a = k * Math.PI / 8;
    let s = 0;
    for (let i = 0; i < mag.length; i++) {
      const c = Math.max(Math.cos(2 * (ang[i] - a)), 0);
      s += c * c * c * mag[i];
    }
    f[24 + k] = s * scale;
  }

  // ---- binary ink over the whole window (np.roll wraps, so does this)
  const N = CH * CW;
  let b = new Float32Array(N), e = new Float32Array(N);
  for (let i = 0; i < N; i++) b[i] = e[i] = v[i] > 0.4 ? 1 : 0;
  // 32..35 stroke thickness: ink surviving 1..4 rounds of erosion
  let cur = e;
  for (let k = 0; k < 4; k++) {
    const nx = new Float32Array(N);
    let s = 0;
    for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
      const i = y * CW + x;
      const m = Math.min(cur[i],
        cur[((y + CH - 1) % CH) * CW + x], cur[((y + 1) % CH) * CW + x],
        cur[y * CW + (x + CW - 1) % CW], cur[y * CW + (x + 1) % CW]);
      nx[i] = m; s += m;
    }
    cur = nx; f[32 + k] = s * 0.1;
  }
  // 36..39 local stroke topology: pixels with 1, 2, 3, 4+ inked neighbours
  for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
    const i = y * CW + x;
    if (!b[i]) continue;
    let nb = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      nb += b[((y + dy + CH) % CH) * CW + (x + dx + CW) % CW];
    }
    if (nb >= 1 && nb < 2) f[36] += 0.1;
    else if (nb >= 2 && nb < 3) f[37] += 0.1;
    else if (nb >= 3 && nb < 4) f[38] += 0.1;
    else if (nb >= 4) f[39] += 0.1;
  }
  // 40..43 connected components: how the ink is broken up
  const lab = new Int32Array(N).fill(-1), stack = new Int32Array(N), sizes = [];
  for (let i = 0; i < N; i++) {
    if (!b[i] || lab[i] >= 0) continue;
    let top = 0, size = 0;
    stack[top++] = i; lab[i] = sizes.length;
    while (top) {
      const p = stack[--top], py = (p / CW) | 0, px2 = p % CW;
      size++;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const ny = py + dy, nx2 = px2 + dx;
        if (ny < 0 || ny >= CH || nx2 < 0 || nx2 >= CW) continue;
        const q = ny * CW + nx2;
        if (b[q] && lab[q] < 0) { lab[q] = sizes.length; stack[top++] = q; }
      }
    }
    sizes.push(size);
  }
  if (sizes.length) {
    const tot = sizes.reduce((a, c) => a + c, 0), mean = tot / sizes.length;
    let mx = 0, varr = 0;
    for (const s of sizes) { mx = Math.max(mx, s); varr += (s - mean) * (s - mean); }
    f[40] = Math.log1p(sizes.length) * 4;
    f[41] = mx / tot * 10;
    f[42] = Math.log1p(mean) * 3;
    f[43] = Math.log1p(Math.sqrt(varr / sizes.length)) * 3;
  }
  // 44..47 horizontal structure: inked column runs and the gaps between them
  const cc = new Float32Array(bw);
  let ccmax = 0;
  for (let x = 0; x < bw; x++) {
    let s = 0;
    for (let y = 0; y < bh; y++) s += v[(r0 + y) * CW + c0 + x];
    cc[x] = s; ccmax = Math.max(ccmax, s);
  }
  const on = [], starts = [];
  let onCount = 0;
  for (let x = 0; x < bw; x++) {
    const o = cc[x] > 0.08 * ccmax + 1e-9 ? 1 : 0;
    on.push(o); onCount += o;
    if (x > 0 && o && !on[x - 1]) starts.push(x);
  }
  f[44] = starts.length * 2;
  f[45] = onCount / bw * 20;
  if (starts.length > 1) {
    const gaps = [];
    for (let i = 1; i < starts.length; i++) gaps.push(starts[i] - starts[i - 1]);
    const m = gaps.reduce((a, c) => a + c, 0) / gaps.length;
    let varr = 0; for (const g of gaps) varr += (g - m) * (g - m);
    f[46] = Math.log1p(m) * 4;
    f[47] = Math.sqrt(varr / gaps.length) / (m + 1e-6) * 8;
  }
  // 48..51 vertical structure: baseline sharpness and row runs
  const rp = new Float32Array(bh);
  let rmax2 = 0, rsum = 0;
  for (let y = 0; y < bh; y++) {
    let s = 0;
    for (let x = 0; x < bw; x++) s += v[(r0 + y) * CW + c0 + x];
    rp[y] = s; rmax2 = Math.max(rmax2, s); rsum += s;
  }
  const rmean = rsum / bh;
  let hi2 = 0, runs = 0, prev = 0;
  for (let y = 0; y < bh; y++) {
    if (rp[y] > 0.3 * rmax2) hi2++;
    const o = rp[y] > rmean ? 1 : 0;
    if (y > 0 && o && !prev) runs++;
    prev = o;
  }
  f[48] = rmax2 / (rmean + 1e-6) * 2;
  f[49] = hi2 / bh * 20;
  f[50] = runs * 4;
  f[51] = bh / CH * 20;
  // 52..55 how much ink there is and how big the inked box is
  let vsum = 0;
  for (let i = 0; i < N; i++) vsum += v[i];
  f[52] = vsum * 0.25;
  f[53] = bw / CW * 20;
  f[54] = bh / Math.max(bw, 1) * 20;
  f[55] = rsum / (bw * bh) * 20;
  return f;
}
