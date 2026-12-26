// Find candidate ink marks on a scanned page. Plain image processing, no learning.
// A port of tools/proposals.py: the brain only ever sees the crops this returns.

export const MARGIN = 0.14, OUT_W = 96, OUT_H = 32;

export function binarise(gray, W, H) {
  const sample = [];
  for (let i = 0; i < gray.length; i += Math.max(1, (gray.length / 20000) | 0)) sample.push(gray[i]);
  sample.sort((a, b) => a - b);
  const paper = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.85))];
  const th = paper - 0.22 * Math.max(paper, 1);
  const b = new Uint8Array(W * H);
  for (let i = 0; i < b.length; i++) b[i] = gray[i] < th ? 1 : 0;
  return b;
}

function dilate(b, W, H, rx, ry) {
  const a = new Uint8Array(W * H), out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {            // horizontal pass
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (b[y * W + x]) run = rx; else if (run > 0) run--;
      if (run > 0 || b[y * W + x]) a[y * W + x] = 1;
    }
    run = 0;
    for (let x = W - 1; x >= 0; x--) {
      if (b[y * W + x]) run = rx; else if (run > 0) run--;
      if (run > 0 || b[y * W + x]) a[y * W + x] = 1;
    }
  }
  for (let x = 0; x < W; x++) {            // vertical pass
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (a[y * W + x]) run = ry; else if (run > 0) run--;
      if (run > 0 || a[y * W + x]) out[y * W + x] = 1;
    }
    run = 0;
    for (let y = H - 1; y >= 0; y--) {
      if (a[y * W + x]) run = ry; else if (run > 0) run--;
      if (run > 0 || a[y * W + x]) out[y * W + x] = 1;
    }
  }
  return out;
}

export function boxes(gray, W, H, opt = {}) {
  const { minW = 0.012, maxW = 0.9, minH = 0.004, maxH = 0.35, limit = 60 } = opt;
  const b = binarise(gray, W, H);
  const g = Math.max(2, Math.round(W * 0.012));
  const d = dilate(b, W, H, g, Math.max(2, (g / 3) | 0));
  const lab = new Int32Array(W * H).fill(-1), stack = new Int32Array(W * H);
  const out = [];
  for (let i = 0; i < d.length; i++) {
    if (!d[i] || lab[i] >= 0) continue;
    let top = 0, x0 = W, x1 = 0, y0 = H, y1 = 0, ink = 0, area = 0;
    stack[top++] = i; lab[i] = 1;
    while (top) {
      const p = stack[--top], py = (p / W) | 0, px = p % W;
      area++; ink += b[p];
      if (px < x0) x0 = px; if (px > x1) x1 = px;
      if (py < y0) y0 = py; if (py > y1) y1 = py;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const ny = py + dy, nx = px + dx;
        if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
        const q = ny * W + nx;
        if (d[q] && lab[q] < 0) { lab[q] = 1; stack[top++] = q; }
      }
    }
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (w < minW * W || w > maxW * W || h < minH * H || h > maxH * H) continue;
    if (ink / (w * h) < 0.02) continue;
    out.push([x0, y0, w, h]);
  }
  out.sort((a, c) => c[2] * c[3] - a[2] * a[3]);
  return out.slice(0, limit);
}

// Letterbox a box into OUT_H x OUT_W, keeping its aspect ratio.
export function crop(gray, W, H, box) {
  const [bx, by, bw, bh] = box.map(v => Math.round(v));
  const mx = ((bw * MARGIN) | 0) + 2, my = ((bh * MARGIN) | 0) + 2;
  const x0 = Math.max(0, bx - mx), y0 = Math.max(0, by - my);
  const x1 = Math.min(W, bx + bw + mx), y1 = Math.min(H, by + bh + my);
  const sw = Math.max(1, x1 - x0), sh = Math.max(1, y1 - y0);
  const s = Math.min(OUT_W / sw, OUT_H / sh);
  const tw = Math.max(1, Math.round(sw * s)), th = Math.max(1, Math.round(sh * s));
  const out = new Uint8Array(OUT_W * OUT_H).fill(255);
  const oy = ((OUT_H - th) / 2) | 0, ox = ((OUT_W - tw) / 2) | 0;
  for (let y = 0; y < th; y++) {
    const sy = y0 + (((y + 0.5) * sh / th) | 0);
    for (let x = 0; x < tw; x++) {
      const sx = x0 + (((x + 0.5) * sw / tw) | 0);
      out[(oy + y) * OUT_W + ox + x] = gray[sy * W + sx];
    }
  }
  return out;
}

export function iou(a, b) {
  const ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9);
}
