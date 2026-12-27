// The mushroom body, wired from the FlyWire connectome.
// A port of tools/brain.py; test/test_brain.py checks the two agree.
//
// Nothing in the wiring is fitted. The only numbers that ever change are the
// KC->MBON weights in `w`, and they change only in `learn`, by the
// dopamine-gated rule. There is no gradient and no backward pass.

export const R_MAX = 165, SIGMA = 12, M_INH = 10.63;   // Olsen & Wilson 2010
// sparsity sets the APL threshold at that quantile of the Kenyon-cell drive;
// the per-cell APL weighting then lets about 7% of cells through, not 3%.
export const DEFAULTS = { sparsity: 0.03, wMin: 0.02, wMax: 2.5, vScale: 0.35 };

export function parseConnectome(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'FLYB') throw new Error('bad connectome file');
  const nG = dv.getUint16(4, true), nK = dv.getUint16(6, true), nM = dv.getUint16(8, true);
  const nPK = dv.getUint32(10, true), nKM = dv.getUint32(14, true);
  let o = 18;
  const pk = { k: new Uint16Array(nPK), g: new Uint8Array(nPK), v: new Int16Array(nPK) };
  for (let i = 0; i < nPK; i++, o += 5) {
    pk.k[i] = dv.getUint16(o, true); pk.g[i] = dv.getUint8(o + 2); pk.v[i] = dv.getInt16(o + 3, true);
  }
  const km = { k: new Uint16Array(nKM), m: new Uint8Array(nKM), s: new Uint16Array(nKM) };
  for (let i = 0; i < nKM; i++, o += 5) {
    km.k[i] = dv.getUint16(o, true); km.m[i] = dv.getUint8(o + 2); km.s[i] = dv.getUint16(o + 3, true);
  }
  const k2a = new Uint16Array(nK), a2k = new Uint16Array(nK);
  for (let i = 0; i < nK; i++, o += 2) k2a[i] = dv.getUint16(o, true);
  for (let i = 0; i < nK; i++, o += 2) a2k[i] = dv.getUint16(o, true);
  return { nG, nK, nM, pk, km, k2a, a2k };
}

export class Brain {
  constructor(conn, meta, nClasses, opt = {}) {
    Object.assign(this, DEFAULTS, opt);
    this.nG = conn.nG; this.nK = conn.nK; this.nM = conn.nM; this.nC = nClasses;
    this.meta = meta;
    this.gain = new Float32Array(this.nG).fill(1);

    // PN -> KC claws, as a list per Kenyon cell
    const cnt = new Uint16Array(this.nK);
    for (let i = 0; i < conn.pk.k.length; i++) cnt[conn.pk.k[i]]++;
    this.kcOff = new Uint32Array(this.nK + 1);
    for (let i = 0; i < this.nK; i++) this.kcOff[i + 1] = this.kcOff[i] + cnt[i];
    this.kcGlom = new Uint8Array(conn.pk.k.length);
    this.kcW = new Float32Array(conn.pk.k.length);
    const fill = this.kcOff.slice(0, this.nK);
    this.claw = new Float32Array(this.nK);
    for (let i = 0; i < conn.pk.k.length; i++) {
      const k = conn.pk.k[i], p = fill[k]++;
      this.kcGlom[p] = conn.pk.g[i]; this.kcW[p] = conn.pk.v[i];
      this.claw[k] += Math.abs(conn.pk.v[i]);
    }
    for (let k = 0; k < this.nK; k++) this.claw[k] = Math.sqrt(Math.max(this.claw[k], 1));

    // APL -> KC: relative strength of the feedback inhibition each KC receives
    this.aplOut = new Float32Array(this.nK);
    let s = 0;
    for (let k = 0; k < this.nK; k++) s += conn.a2k[k];
    for (let k = 0; k < this.nK; k++) this.aplOut[k] = conn.a2k[k] / (s / this.nK);

    // KC -> MBON, grouped by Kenyon cell, synapse counts normalised per MBON
    const mtot = new Float32Array(this.nM);
    for (let i = 0; i < conn.km.k.length; i++) mtot[conn.km.m[i]] += conn.km.s[i];
    const cnt2 = new Uint16Array(this.nK);
    for (let i = 0; i < conn.km.k.length; i++) cnt2[conn.km.k[i]]++;
    this.mOff = new Uint32Array(this.nK + 1);
    for (let i = 0; i < this.nK; i++) this.mOff[i + 1] = this.mOff[i] + cnt2[i];
    this.mIdx = new Uint8Array(conn.km.k.length);
    this.mW = new Float32Array(conn.km.k.length);
    const fill2 = this.mOff.slice(0, this.nK);
    for (let i = 0; i < conn.km.k.length; i++) {
      const k = conn.km.k[i], p = fill2[k]++;
      this.mIdx[p] = conn.km.m[i];
      this.mW[p] = conn.km.s[i] / Math.max(mtot[conn.km.m[i]], 1);
    }

    // one compartment group per class: MBON types dealt out by their KC input
    const byType = {};
    meta.mbon.forEach(m => { byType[m.type] = (byType[m.type] || 0) + m.kc; });
    const types = Object.keys(byType).sort((a, b) => byType[b] - byType[a]);
    this.typeGroup = {};
    types.forEach((t, i) => { this.typeGroup[t] = i % nClasses; });
    this.group = new Uint8Array(this.nM);
    meta.mbon.forEach((m, i) => { this.group[i] = this.typeGroup[m.type]; });

    // unlearned drive of each group, per Kenyon cell
    this.base = new Float32Array(this.nK * nClasses);
    for (let k = 0; k < this.nK; k++)
      for (let p = this.mOff[k]; p < this.mOff[k + 1]; p++)
        this.base[k * nClasses + this.group[this.mIdx[p]]] += this.mW[p];

    this.pnRate = new Float32Array(this.nG);
    this.kcRate = new Float32Array(this.nK);
    this.active = new Uint16Array(this.nK);
    this.nActive = 0;
    this.driveBuf = new Float32Array(nClasses);
    this.baseBuf = new Float32Array(nClasses);
    this.evid = new Float32Array(nClasses);
    this.dan = new Float32Array(nClasses);
    this.mbonRate = new Float32Array(this.nM);
    this.reset();
  }

  reset() {
    this.w = new Float32Array(this.mW.length).fill(1);
    this.trials = 0;
  }

  setGain(g) { this.gain.set(g); }

  // store / restore a Kenyon-cell code, so a code can be computed once and reused
  encode(x) {
    this.code(x);
    const idx = new Uint16Array(this.nActive), val = new Float32Array(this.nActive);
    for (let i = 0; i < this.nActive; i++) { idx[i] = this.active[i]; val[i] = this.kcRate[this.active[i]]; }
    return { idx, val };
  }

  loadCode(c) {
    this.kcRate.fill(0);
    for (let i = 0; i < c.idx.length; i++) { this.kcRate[c.idx[i]] = c.val[i]; this.active[i] = c.idx[i]; }
    this.nActive = c.idx.length;
    return this.kcRate;
  }

  // shuffle who talks to whom, keeping every synapse count: the wiring control
  shuffleKcToMbon(seed = 1) {
    let s = seed >>> 0;
    const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = this.mIdx.length - 1; i > 0; i--) {
      const j = (rnd() * (i + 1)) | 0;
      let t = this.mIdx[i]; this.mIdx[i] = this.mIdx[j]; this.mIdx[j] = t;
      let u = this.mW[i]; this.mW[i] = this.mW[j]; this.mW[j] = u;
    }
    this.base.fill(0);
    for (let k = 0; k < this.nK; k++)
      for (let p = this.mOff[k]; p < this.mOff[k + 1]; p++)
        this.base[k * this.nC + this.group[this.mIdx[p]]] += this.mW[p];
    this.reset();
  }


  // ---- sensory path -------------------------------------------------
  pn(x) {
    let s = 0;
    for (let g = 0; g < this.nG; g++) s += Math.max(x[g] * this.gain[g], 0);
    const inh = Math.pow(M_INH * s / this.nG, 1.5);
    for (let g = 0; g < this.nG; g++) {
      const v = Math.pow(Math.max(x[g] * this.gain[g], 0), 1.5);
      this.pnRate[g] = R_MAX * v / (Math.pow(SIGMA, 1.5) + v + inh);
    }
    return this.pnRate;
  }

  // Kenyon-cell code: claw input, then APL feedback inhibition down to a fixed sparseness
  kc(pn) {
    const u = this.kcRate;
    for (let k = 0; k < this.nK; k++) {
      let a = 0;
      for (let p = this.kcOff[k]; p < this.kcOff[k + 1]; p++) a += pn[this.kcGlom[p]] * this.kcW[p];
      u[k] = a / this.claw[k];
    }
    const want = Math.max(1, Math.round(this.sparsity * this.nK));
    const sorted = Float32Array.from(u).sort();
    const th = sorted[this.nK - want];
    let sum = 0;
    this.nActive = 0;
    for (let k = 0; k < this.nK; k++) {
      const r = u[k] - th * this.aplOut[k];
      u[k] = r > 0 ? r : 0;
      if (u[k] > 0) { this.active[this.nActive++] = k; sum += u[k]; }
    }
    if (sum > 0) for (let i = 0; i < this.nActive; i++) u[this.active[i]] *= want / sum;
    return u;
  }

  code(x) { return this.kc(this.pn(x)); }

  // ---- readout ------------------------------------------------------
  drive() {
    const d = this.driveBuf.fill(0), b = this.baseBuf.fill(0);
    this.mbonRate.fill(0);
    for (let i = 0; i < this.nActive; i++) {
      const k = this.active[i], r = this.kcRate[k];
      for (let p = this.mOff[k]; p < this.mOff[k + 1]; p++) {
        const m = this.mIdx[p], v = r * this.mW[p] * this.w[p];
        this.mbonRate[m] += v;
        d[this.group[m]] += v;
      }
      for (let c = 0; c < this.nC; c++) b[c] += r * this.base[k * this.nC + c];
    }
    for (let c = 0; c < this.nC; c++) d[c] = b[c] > 1e-9 ? d[c] / b[c] : 1;
    return d;
  }

  evidence() {
    const d = this.drive();
    for (let c = 0; c < this.nC; c++)
      this.evid[c] = Math.min(2, Math.max(-2, (1 - d[c]) / this.vScale));
    return this.evid;
  }

  // what each Kenyon cell has learned: the class whose synapses it has weakened
  // most, and by how much more than its average synapse
  memory() {
    const cls = new Uint8Array(this.nK), depth = new Float32Array(this.nK);
    const sum = new Float32Array(this.nC), n = new Float32Array(this.nC);
    for (let k = 0; k < this.nK; k++) {
      sum.fill(0); n.fill(0);
      for (let p = this.mOff[k]; p < this.mOff[k + 1]; p++) {
        const c = this.group[this.mIdx[p]];
        sum[c] += this.w[p] * this.mW[p]; n[c] += this.mW[p];
      }
      let mean = 0, seen = 0, low = 1e9;
      for (let c = 0; c < this.nC; c++) if (n[c] > 0) {
        const w = sum[c] / n[c];
        mean += w; seen++;
        if (w < low) { low = w; cls[k] = c; }
      }
      depth[k] = seen ? mean / seen - low : 0;
    }
    return { cls, depth };
  }

  classify(x) {
    this.code(x);
    const e = this.evidence();
    let best = 0;
    for (let c = 1; c < this.nC; c++) if (e[c] > e[best]) best = c;
    return best;
  }

  // ---- the learning rule --------------------------------------------
  // One conditioning trial. The dopaminergic neuron of the true class fires;
  // dopamine is what the teaching signal says minus what this input already
  // predicts. Positive dopamine depresses the active synapses in that
  // compartment, negative dopamine lets them recover.
  learn(label, eta) {
    const e = this.evidence();
    for (let c = 0; c < this.nC; c++) this.dan[c] = (c === label ? 1 : 0) - e[c];
    for (let i = 0; i < this.nActive; i++) {
      const k = this.active[i], r = this.kcRate[k];
      for (let p = this.mOff[k]; p < this.mOff[k + 1]; p++) {
        let f = 1 - eta * r * this.dan[this.group[this.mIdx[p]]];
        if (f < 0.1) f = 0.1; else if (f > 2) f = 2;
        let v = this.w[p] * f;
        this.w[p] = v < this.wMin ? this.wMin : (v > this.wMax ? this.wMax : v);
      }
    }
    this.trials++;
    return this.dan;
  }

  // mean synaptic weight each compartment group is left with: what memory looks like
  groupWeight() {
    const sum = new Float64Array(this.nC), n = new Float64Array(this.nC);
    for (let k = 0; k < this.nK; k++)
      for (let p = this.mOff[k]; p < this.mOff[k + 1]; p++) {
        const g = this.group[this.mIdx[p]];
        sum[g] += this.w[p]; n[g]++;
      }
    return Array.from(sum, (s, i) => s / Math.max(n[i], 1));
  }
}
