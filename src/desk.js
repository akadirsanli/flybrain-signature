// The fly at its desk, and the brain inside its head.
//
// Both canvases are driven by real trials: the mark on the sheet is the crop
// the brain is being shown, the lit dots are the Kenyon cells that actually
// fired for it, and the stamp carries the answer the brain gave before it was
// told anything. Nothing here is scripted.

const PHASE = [                       // one trial, in seconds
  ['walk', 0.55],                     // cross the sheet to the next mark
  ['look', 0.60],                     // loupe down, brain lights up
  ['decide', 0.35],                   // the answer settles
  ['stamp', 0.55],                    // stamp down, dopamine arrives
  ['rest', 0.25],
];
const CYCLE = PHASE.reduce((a, p) => a + p[1], 0);

function phaseAt(t) {
  let acc = 0;
  for (const [name, dur] of PHASE) {
    if (t < acc + dur) return [name, (t - acc) / dur];
    acc += dur;
  }
  return ['rest', 1];
}
const ease = u => u * u * (3 - 2 * u);
const clamp01 = u => (u < 0 ? 0 : u > 1 ? 1 : u);

// ---------------------------------------------------------------- the desk
export class Desk {
  constructor(canvas, palette) {
    this.cv = canvas;
    this.pal = palette;
    this.W = 1000;
    this.H = 430;
    this.t = 0;
    this.trial = null;      // {px, truth, guess, names, colours}
    this.done = 0;
    this.stack = [];        // the last few stamped marks, piling up in the tray
    this.resize();
  }

  resize() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const w = this.cv.clientWidth || 600;
    this.sc = w / this.W;
    this.cv.width = Math.round(w * dpr);
    this.cv.height = Math.round(this.H * this.sc * dpr);
    this.cv.style.height = this.H * this.sc + 'px';
    this.dpr = dpr;
  }

  setTrial(tr) {
    this.trial = tr;
    this.t = 0;
  }

  // the mark sits here on the sheet
  get markBox() { return { x: 300, y: 212, w: 250, h: 83 }; }

  draw(dt) {
    if (!this.paused) this.t += dt;
    const [phase, u] = phaseAt(this.t);
    const g = this.cv.getContext('2d');
    g.setTransform(this.sc * this.dpr, 0, 0, this.sc * this.dpr, 0, 0);
    g.clearRect(0, 0, this.W, this.H);
    const P = this.pal;

    this.drawDesk(g);
    this.drawSheet(g, phase, u);
    const mb = this.markBox;

    // the fly walks in from the right and settles just past the mark
    const home = mb.x + mb.w + 42;
    let fx = home, lean = 0, loupe = 0;
    if (phase === 'walk') { fx = home + 200 * (1 - ease(u)); }
    else if (phase === 'look') { lean = ease(u); loupe = ease(u); }
    else if (phase === 'decide') { lean = 1; loupe = 1; }
    else if (phase === 'stamp') { lean = 1 - ease(u) * 0.6; loupe = 1 - ease(u); }
    else { fx = home + 200 * ease(u); }

    this.drawTray(g);
    if (phase === 'stamp') this.drawStamp(g, u, mb);
    this.drawFly(g, fx, mb.y + mb.h + 18, phase, u, lean, loupe);
    if (phase === 'stamp' && u > 0.42) this.drawVerdict(g, mb, (u - 0.42) / 0.58);
    this.drawCounter(g);
  }

  drawDesk(g) {
    const P = this.pal, H = this.H;
    g.fillStyle = P.wall; g.fillRect(0, 0, this.W, H);
    g.fillStyle = P.desk; g.fillRect(0, 108, this.W, H - 108);
    g.strokeStyle = P.deskLine; g.lineWidth = 1;
    for (let y = 150; y < H; y += 34) {           // wood grain
      g.beginPath();
      for (let x = 0; x <= this.W; x += 20)
        g.lineTo(x, y + Math.sin((x + y) / 90) * 3);
      g.stroke();
    }
    g.fillStyle = P.deskEdge; g.fillRect(0, 104, this.W, 5);
    // a lamp cone from the top left
    const grd = g.createLinearGradient(140, 0, 420, H);
    grd.addColorStop(0, P.lamp); grd.addColorStop(1, P.lampOut);
    g.fillStyle = grd;
    g.beginPath(); g.moveTo(80, 0); g.lineTo(300, 0); g.lineTo(760, H); g.lineTo(0, H);
    g.closePath(); g.fill();
  }

  drawSheet(g, phase, u) {
    const P = this.pal, mb = this.markBox;
    g.save();
    g.translate(140, 120);
    g.rotate(-0.018);
    g.fillStyle = 'rgba(0,0,0,.18)';
    g.fillRect(8, 10, 640, 290);
    g.fillStyle = P.paper; g.fillRect(0, 0, 640, 290);
    g.strokeStyle = P.sheetEdge; g.lineWidth = 1; g.strokeRect(0.5, 0.5, 639, 289);
    g.fillStyle = P.printLine;
    let seed = 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
    for (let row = 0; row < 11; row++) {         // lines of printed text
      const y = 26 + row * 22;
      if (y > 60 && y < 190) continue;           // leave room for the mark
      let x = 28;
      while (x < 600) {
        const w = 16 + rnd() * 54;
        if (x + w > 600) break;
        g.fillRect(x, y, w, 6);
        x += w + 9;
      }
    }
    g.restore();

    // the mark the brain is looking at, drawn large
    if (!this.trial) return;
    const { px } = this.trial;
    if (!this._markCv) {
      this._markCv = document.createElement('canvas');
      this._markCv.width = 96; this._markCv.height = 32;
    }
    const mg = this._markCv.getContext('2d');
    const im = mg.createImageData(96, 32);
    for (let i = 0; i < px.length; i++) {
      const v = px[i];
      im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = v;
      im.data[i * 4 + 3] = 255 - v;              // white stays transparent
    }
    mg.putImageData(im, 0, 0);
    g.save();
    g.translate(140, 120); g.rotate(-0.018); g.translate(-140, -120);
    g.imageSmoothingEnabled = true;
    g.globalAlpha = 0.92;
    g.drawImage(this._markCv, mb.x, mb.y, mb.w, mb.h);
    g.globalAlpha = 1;
    g.restore();
  }

  drawTray(g) {
    const P = this.pal;
    g.save();
    g.translate(828, 190);
    for (let i = 0; i < this.stack.length; i++) {
      const s = this.stack[i], y = -i * 4;
      g.fillStyle = P.paper;
      g.fillRect(-62 + (i % 3) * 2, y, 124, 32);
      g.fillStyle = s.colour;
      g.fillRect(-56 + (i % 3) * 2, y + 22, 40, 5);
      g.fillStyle = P.printLine;
      g.fillRect(-56 + (i % 3) * 2, y + 7, 70, 5);
    }
    g.strokeStyle = P.trayLine; g.lineWidth = 3;
    g.beginPath();
    g.moveTo(-74, -6); g.lineTo(-74, 40); g.lineTo(74, 40); g.lineTo(74, -6);
    g.stroke();
    g.fillStyle = P.dim; g.font = '600 13px Inter,sans-serif'; g.textAlign = 'center';
    g.fillText('done', 0, 62);
    g.restore();
    g.textAlign = 'left';
  }

  drawStamp(g, u, mb) {
    const P = this.pal;
    const drop = u < 0.42 ? ease(u / 0.42) : 1 - ease(clamp01((u - 0.42) / 0.5)) * 0.9;
    const y = mb.y - 128 + drop * 104;
    const col = this.trial ? this.trial.colour : P.dim;
    g.save();
    g.translate(mb.x + mb.w / 2, y);
    g.fillStyle = P.stampWood;
    g.fillRect(-16, -62, 32, 40);                 // handle
    g.fillRect(-44, -26, 88, 16);                 // body
    g.fillStyle = col;
    g.fillRect(-44, -10, 88, 12);                 // inked face
    g.restore();
  }

  drawVerdict(g, mb, u) {
    if (!this.trial) return;
    const name = this.trial.names[this.trial.guess];
    g.save();
    g.globalAlpha = Math.min(1, u * 2);
    g.translate(mb.x + mb.w / 2, mb.y - 16);
    g.rotate(-0.07);
    const s = 1.5 - 0.5 * ease(Math.min(1, u * 1.6));
    g.scale(s, s);
    g.strokeStyle = this.trial.colour; g.lineWidth = 3;
    g.font = '800 26px "Space Grotesk",Inter,sans-serif';
    g.textAlign = 'center'; g.textBaseline = 'middle';
    const w = g.measureText(name.toUpperCase()).width + 34;
    g.strokeRect(-w / 2, -22, w, 44);
    g.fillStyle = this.trial.colour;
    g.fillText(name.toUpperCase(), 0, 2);
    g.restore();
    g.textAlign = 'left'; g.textBaseline = 'alphabetic';
  }

  drawCounter(g) {
    g.fillStyle = this.pal.dim;
    g.font = '600 13px ui-monospace,monospace';
    g.fillText(this.done.toLocaleString('en-US') +
               (this.done === 1 ? ' mark examined' : ' marks examined'), 22, 32);
  }

  // ---- the fly itself ----------------------------------------------------
  // Side view, facing left, standing on the sheet. Proportions follow a real
  // Drosophila: short bristly thorax, banded abdomen, one wing pair held back,
  // and the aristate antennae that in the animal would be doing the smelling.
  drawFly(g, x, groundY, phase, u, lean, loupe) {
    const P = this.pal;
    const walking = phase === 'walk' || phase === 'rest';
    const step = walking ? this.t * 12 : 0;
    const bob = walking ? Math.sin(step * 2) * 2.4 : Math.sin(this.t * 3) * 0.8;

    g.save();
    g.translate(x, groundY + bob);
    g.scale(-1, 1);                                // face left, towards the mark

    g.save(); g.scale(1, 0.22);                    // shadow on the paper
    g.fillStyle = 'rgba(0,0,0,.20)';
    g.beginPath(); g.arc(14, (2 - bob) / 0.22, 52, 0, 7); g.fill();
    g.restore();

    g.rotate(-lean * 0.3);
    this.drawLegs(g, step, walking, lean, bob);

    // wings, held back over the abdomen
    const flick = walking ? Math.sin(this.t * 24) * 0.09 : Math.sin(this.t * 1.6) * 0.025;
    for (const [dy, al, len] of [[3, 0.55, 80], [-6, 0.75, 74]]) {
      g.save();
      g.translate(4, -62 + dy); g.rotate(0.3 + flick);
      g.fillStyle = P.flyWing; g.globalAlpha = al;
      g.beginPath(); g.ellipse(len / 2, 0, len / 2, 15, 0, 0, 7); g.fill();
      g.globalAlpha = Math.min(1, al + 0.2);
      g.strokeStyle = P.flyWingEdge; g.lineWidth = 1.6;
      g.beginPath(); g.ellipse(len / 2, 0, len / 2, 15, 0, 0, 7); g.stroke();
      g.strokeStyle = P.flyVein; g.globalAlpha = al * 0.95; g.lineWidth = 1.1;
      for (const k of [-7, -1, 6]) {
        g.beginPath();
        g.moveTo(4, k * 0.3); g.quadraticCurveTo(len * 0.6, k, len - 6, k * 1.1);
        g.stroke();
      }
      g.restore();
    }
    g.globalAlpha = 1;

    // abdomen, tapering back, with its bands
    g.save();
    g.translate(46, -46); g.rotate(0.14);
    g.fillStyle = P.flyBody;
    g.beginPath(); g.ellipse(0, 0, 34, 22, 0, 0, 7); g.fill();
    g.save();
    g.beginPath(); g.ellipse(0, 0, 34, 22, 0, 0, 7); g.clip();
    g.fillStyle = P.flyBand;
    for (let i = 0; i < 4; i++) g.fillRect(-14 + i * 14, -26, 8, 52);
    g.restore();
    g.fillStyle = 'rgba(255,255,255,.14)';         // a highlight along the back
    g.beginPath(); g.ellipse(-4, -11, 22, 5, 0.08, 0, 7); g.fill();
    g.restore();

    // thorax
    g.fillStyle = P.flyThorax;
    g.beginPath(); g.ellipse(0, -52, 28, 24, 0.06, 0, 7); g.fill();
    g.fillStyle = 'rgba(255,255,255,.12)';
    g.beginPath(); g.ellipse(-4, -64, 17, 7, 0.1, 0, 7); g.fill();
    g.strokeStyle = P.flyBristle; g.lineWidth = 1.5;
    for (let i = 0; i < 8; i++) {                  // dorsal bristles
      const a = -2.75 + i * 0.3;
      g.beginPath();
      g.moveTo(Math.cos(a) * 25, -52 + Math.sin(a) * 21);
      g.lineTo(Math.cos(a) * 36, -52 + Math.sin(a) * 31);
      g.stroke();
    }

    // head, tipped down while it looks
    g.save();
    g.translate(-28, -50); g.rotate(-lean * 0.45);
    g.fillStyle = P.flyThorax;
    g.beginPath(); g.ellipse(0, 0, 19, 18, 0, 0, 7); g.fill();
    g.fillStyle = P.flyEye;                        // compound eye
    g.beginPath(); g.ellipse(-6, -3, 13.5, 14.5, -0.18, 0, 7); g.fill();
    g.save();                                      // ommatidia
    g.beginPath(); g.ellipse(-6, -3, 13.5, 14.5, -0.18, 0, 7); g.clip();
    g.strokeStyle = 'rgba(0,0,0,.16)'; g.lineWidth = 0.9;
    for (let k = -14; k <= 14; k += 4) {
      g.beginPath(); g.moveTo(-6 + k, -18); g.lineTo(-6 + k, 12); g.stroke();
      g.beginPath(); g.moveTo(-20, -3 + k); g.lineTo(8, -3 + k); g.stroke();
    }
    g.restore();
    g.fillStyle = P.flyEyeHi;
    g.beginPath(); g.ellipse(-11, -8, 4.2, 3.6, -0.2, 0, 7); g.fill();

    const tw = Math.sin(this.t * 10) * 0.16 * (phase === 'look' ? 1 : 0.2);
    for (const sgn of [-1, 1]) {                   // antennae, with their aristae
      g.save(); g.translate(-9, 5 * sgn + 2); g.rotate(-0.5 * sgn + tw * sgn);
      g.strokeStyle = P.flyBristle; g.lineWidth = 2.2;
      g.beginPath(); g.moveTo(0, 0); g.lineTo(-9, 6); g.stroke();
      g.fillStyle = P.flyBand;
      g.beginPath(); g.ellipse(-12, 8, 6, 4, 0.5, 0, 7); g.fill();
      g.lineWidth = 1; g.strokeStyle = P.flyBristle;
      for (const a of [-0.3, 0, 0.3]) {
        g.beginPath(); g.moveTo(-15, 9);
        g.lineTo(-15 - 11 * Math.cos(a), 9 - 11 * Math.sin(a + 0.5));
        g.stroke();
      }
      g.restore();
    }
    g.strokeStyle = P.flyBand; g.lineWidth = 3.4;  // proboscis, extended as it peers
    g.beginPath(); g.moveTo(-3, 13); g.lineTo(-5, 20 + lean * 6); g.stroke();
    g.restore();

    // the loupe, held up by the front pair of legs
    if (loupe > 0.02) {
      g.save();
      g.globalAlpha = loupe;
      g.translate(-74, -30 + (1 - loupe) * 30);
      g.rotate(0.3);
      g.fillStyle = P.loupeGlass;
      g.beginPath(); g.arc(0, 0, 25, 0, 7); g.fill();
      g.strokeStyle = 'rgba(255,255,255,.5)'; g.lineWidth = 2;
      g.beginPath(); g.arc(-7, -7, 9, 2.6, 4.6); g.stroke();
      g.strokeStyle = P.loupeRim; g.lineWidth = 4.5;
      g.beginPath(); g.arc(0, 0, 26, 0, 7); g.stroke();
      g.lineWidth = 5.5; g.lineCap = 'round';
      g.beginPath(); g.moveTo(18, 19); g.lineTo(36, 37); g.stroke();
      g.restore();
    }
    g.restore();
  }

  drawLegs(g, step, walking, lean, bob) {
    const P = this.pal;
    g.lineCap = 'round';
    // hip x, resting foot x, phase offset — front pair reaches forward
    const legs = [[-20, -64, 0], [0, -14, 2.1], [22, 46, 4.2]];
    legs.forEach(([hx, footX, off], i) => {
      const ph = step + off;
      const lift = walking ? Math.max(0, Math.sin(ph)) * 9 : 0;
      const slide = walking ? Math.cos(ph) * 11 : 0;
      const fx = footX + slide;
      const fy = -lift - bob;
      const hy = -34;
      // knee: raised above the line from hip to foot, so the leg bends like a fly's
      const mx = (hx + fx) / 2, my = (hy + fy) / 2;
      const kx = mx + (i === 0 ? -6 : 4), ky = my - 20 - lift * 0.4;
      g.strokeStyle = P.flyLeg;
      g.lineWidth = 3.4;
      g.beginPath(); g.moveTo(hx, hy); g.lineTo(kx, ky); g.stroke();
      g.lineWidth = 2.4;
      g.beginPath(); g.moveTo(kx, ky); g.lineTo(fx, fy); g.stroke();
      g.lineWidth = 1.7;                           // tarsus, flat on the paper
      g.beginPath();
      g.moveTo(fx, fy); g.lineTo(fx - 9, fy + 1.5);
      g.stroke();
      g.strokeStyle = P.flyBristle; g.lineWidth = 1;
      for (const f of [0.35, 0.65]) {              // leg bristles
        const bx = kx + (fx - kx) * f, by = ky + (fy - ky) * f;
        g.beginPath(); g.moveTo(bx, by); g.lineTo(bx + 5, by - 4); g.stroke();
      }
    });
  }
}

// ------------------------------------------------------- the brain, live
export class BrainView {
  /** aspect: the shape to crop to, so this sits level with the desk beside it. */
  constructor(canvas, skel, palette, aspect = 1000 / 430) {
    this.cv = canvas;
    this.sk = skel;
    this.pal = palette;
    // Frame the mushroom body itself: the Kenyon cells and the output neurons
    // among them, with a margin, rather than the whole brain the skeletons
    // happen to cross.
    const pts = skel.kc.filter(Boolean);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (const [x, y] of pts) {
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    let w = (x1 - x0) * 1.5, h = (y1 - y0) * 1.18;
    if (w / h < aspect) w = h * aspect; else h = w / aspect;
    this.ox = cx - w / 2;
    this.oy = cy - h / 2;
    this.W = w;
    this.H = h;
    this.lit = new Float32Array(skel.kc.length);   // glow per Kenyon cell, decays
    this.mbonLit = new Float32Array(skel.mbon.length);
    this.danFlash = 0;
    this.resize();
  }

  resize() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const w = this.cv.clientWidth || 600;
    this.sc = w / this.W;
    this.cv.width = Math.round(w * dpr);
    this.cv.height = Math.round(this.H * this.sc * dpr);
    this.cv.style.height = this.H * this.sc + 'px';
    this.dpr = dpr;
    this._bg = null;
  }

  /** brain: the live Brain; group: winning compartment; dopamine: 0..1.
   *  The code stays lit while the mark is being examined (hold), then fades. */
  fire(brain, group, dopamine) {
    this.hold = true;
    for (let i = 0; i < brain.nActive; i++) {
      const k = brain.active[i];
      if (k < this.lit.length) this.lit[k] = 1;
    }
    for (let m = 0; m < this.mbonLit.length; m++)
      if (brain.group[m] === group) this.mbonLit[m] = 1;
    this.danFlash = Math.max(this.danFlash, dopamine);
  }

  background(g) {
    // the skeletons never move, so draw them once into an offscreen canvas
    const c = document.createElement('canvas');
    c.width = this.cv.width; c.height = this.cv.height;
    const b = c.getContext('2d');
    b.setTransform(this.sc * this.dpr, 0, 0, this.sc * this.dpr,
                   -this.ox * this.sc * this.dpr, -this.oy * this.sc * this.dpr);
    const P = this.pal;
    const col = { KC: P.skKC, MBON: P.skMBON, PN: P.skPN, DAN: P.skDAN, APL: P.skAPL };
    b.lineWidth = 1 / this.sc;
    b.lineJoin = 'round';
    for (const cell of this.sk.cells) {
      b.strokeStyle = col[cell.tag.split(':')[0]] || P.skAPL;
      for (const line of cell.lines) {
        b.beginPath();
        line.forEach(([x, y], i) => (i ? b.lineTo(x, y) : b.moveTo(x, y)));
        b.stroke();
      }
    }
    return c;
  }

  draw(dt) {
    const g = this.cv.getContext('2d');
    const P = this.pal;
    if (!this._bg) this._bg = this.background(g);
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = P.brainBg;
    g.fillRect(0, 0, this.cv.width, this.cv.height);
    g.drawImage(this._bg, 0, 0);
    g.setTransform(this.sc * this.dpr, 0, 0, this.sc * this.dpr,
                   -this.ox * this.sc * this.dpr, -this.oy * this.sc * this.dpr);

    const decay = this.hold ? 1 : Math.pow(0.1, dt);
    this.danFlash *= Math.pow(0.05, dt);

    // every Kenyon cell, at its measured position
    const kc = this.sk.kc;
    g.fillStyle = P.kcOff;
    for (let i = 0; i < kc.length; i++) {
      const p = kc[i];
      if (!p || this.lit[i] > 0.04) continue;
      g.fillRect(p[0] - 0.8, p[1] - 0.8, 1.6, 1.6);
    }
    for (let i = 0; i < kc.length; i++) {
      const p = kc[i];
      if (!p || this.lit[i] <= 0.04) continue;
      const a = this.lit[i];
      g.globalAlpha = 0.25 * a;
      g.fillStyle = P.kcOn;
      g.beginPath(); g.arc(p[0], p[1], 5.5, 0, 7); g.fill();
      g.globalAlpha = Math.min(1, 0.45 + a);
      g.beginPath(); g.arc(p[0], p[1], 2.1, 0, 7); g.fill();
      this.lit[i] *= decay;
    }
    g.globalAlpha = 1;

    // dopaminergic neurons flash when the teaching signal arrives
    if (this.danFlash > 0.02) {
      g.fillStyle = P.danOn;
      g.globalAlpha = this.danFlash;
      for (const p of this.sk.dan) {
        g.beginPath(); g.arc(p[0], p[1], 3.4, 0, 7); g.fill();
      }
      g.globalAlpha = 1;
    }

    // output neurons: the compartment that answered lights up
    for (let m = 0; m < this.sk.mbon.length; m++) {
      const p = this.sk.mbon[m];
      if (!p) continue;
      const a = this.mbonLit[m];
      if (a > 0.04) {
        g.globalAlpha = 0.3 * a;
        g.fillStyle = P.mbonOn;
        g.beginPath(); g.arc(p[0], p[1], 13, 0, 7); g.fill();
        g.globalAlpha = 1;
        this.mbonLit[m] *= decay;
      }
      g.fillStyle = a > 0.04 ? P.mbonOn : P.mbonOff;
      g.beginPath(); g.arc(p[0], p[1], a > 0.04 ? 4.6 : 3.2, 0, 7); g.fill();
    }
    g.globalAlpha = 1;
  }
}
