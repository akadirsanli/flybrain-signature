// The fly at its desk. The mark on the sheet is the crop the brain is being
// shown and the stamp is the answer the brain gave, before it was told anything.
// The fly itself is a drawing: a real one does not own a loupe.

export const PHASE = [                // one trial, in seconds
  ['walk', 0.60],                     // cross the sheet to the next mark
  ['look', 1.50],                     // loupe down: glomeruli, then Kenyon cells
  ['decide', 0.70],                   // the output neurons, and so the answer
  ['stamp', 1.00],                    // stamp down; dopamine, if it is learning
  ['rest', 0.45],
];
export const CYCLE = PHASE.reduce((a, p) => a + p[1], 0);

export function phaseAt(t) {
  let acc = 0;
  for (const [name, dur] of PHASE) {
    if (t < acc + dur) return [name, (t - acc) / dur];
    acc += dur;
  }
  return ['rest', 1];
}
export const ease = u => u * u * (3 - 2 * u);
export const clamp01 = u => (u < 0 ? 0 : u > 1 ? 1 : u);

// ---------------------------------------------------------------- the desk
export class Desk {
  constructor(canvas, palette) {
    this.cv = canvas;
    this.pal = palette;
    this.W = 600; this.H = 335;      // what is shown of the 1000 x 430 scene
    this.ox = 215; this.oy = 95;
    this.t = 0;
    this.trial = null;      // {px, truth, guess, names, colours}
    this.done = 0;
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
    const k = this.sc * this.dpr;
    g.setTransform(k, 0, 0, k, -this.ox * k, -this.oy * k);
    const P = this.pal;

    this.drawDesk(g);
    this.drawSheet(g, phase, u);
    const mb = this.markBox;

    // the fly walks in from the right and settles just past the mark
    const home = mb.x + mb.w - 18;
    let fx = home, lean = 0, loupe = 0;
    if (phase === 'walk') { fx = home + 200 * (1 - ease(u)); }
    else if (phase === 'look') { lean = ease(u); loupe = ease(u); }
    else if (phase === 'decide') { lean = 1; loupe = 1; }
    else if (phase === 'stamp') { lean = 1 - ease(u) * 0.6; loupe = 1 - ease(u); }
    else { fx = home + 200 * ease(u); }

    if (phase === 'stamp') this.drawStamp(g, u, mb);
    this.drawFly(g, fx, mb.y + mb.h - 18, phase, u, lean, loupe);
    if (phase === 'stamp' && u > 0.42) this.drawVerdict(g, mb, (u - 0.42) / 0.58);
    if (phase === 'rest') this.drawVerdict(g, mb, 1);
    this.drawCounter(g);
  }

  drawDesk(g) {
    const P = this.pal, W = 1000, H = 430;
    g.fillStyle = P.wall; g.fillRect(0, 0, W, H);
    g.fillStyle = P.desk; g.fillRect(0, 108, W, H - 108);
    g.strokeStyle = P.deskLine; g.lineWidth = 1;
    for (let y = 150; y < H; y += 34) {           // wood grain
      g.beginPath();
      for (let x = 0; x <= W; x += 20)
        g.lineTo(x, y + Math.sin((x + y) / 90) * 3);
      g.stroke();
    }
    g.fillStyle = P.deskEdge; g.fillRect(0, 104, W, 5);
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

  drawStamp(g, u, mb) {
    const P = this.pal;
    const drop = u < 0.42 ? ease(u / 0.42) : 1 - ease(clamp01((u - 0.5) / 0.45));
    const y = mb.y - 260 + drop * 236;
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
    const H0 = this.H - 12;
    g.fillStyle = this.pal.dim;
    g.font = '600 13px ui-monospace,monospace';
    g.fillText(this.done.toLocaleString('en-US') +
               (this.done === 1 ? ' mark examined' : ' marks examined'), this.ox + 12, this.oy + H0);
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
    // drawn facing left, towards the mark; it turns round to leave
    if (phase === 'rest') g.scale(-1, 1);

    g.save(); g.scale(1, 0.22);                    // shadow on the paper
    g.fillStyle = 'rgba(0,0,0,.20)';
    g.beginPath(); g.arc(14, (2 - bob) / 0.22, 52, 0, 7); g.fill();
    g.restore();

    g.rotate(-lean * 0.1);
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
