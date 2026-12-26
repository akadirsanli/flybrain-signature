// The honest numbers: train the brain under each condition, several seeds,
// and score on crops from documents that were never trained on.
//
//   node tools/benchmark.mjs <assets_dir> <bench.bin> [seeds]
//
// Uses src/brain.js, the same code the page runs.
import { readFileSync } from 'fs';
import { fileURLToPath } from 'url';
import path from 'path';
import { Brain, parseConnectome } from '../src/brain.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const assets = process.argv[2] || path.join(here, '..', 'assets');
const benchPath = process.argv[3] || '/tmp/bench.bin';
const SEEDS = +(process.argv[4] || 5);
const PLAN = 16000, ETA0 = 0.3, ETA_DECAY = 0.15;
const CLASSES = ['signature', 'initials', 'date', 'redaction', 'print'];

const bb = readFileSync(benchPath);
const dv = new DataView(bb.buffer, bb.byteOffset, bb.byteLength);
const n = dv.getUint32(0, true), nCh = dv.getUint32(4, true);
let o = 8;
const F = [];
for (let i = 0; i < n; i++) { F.push(new Float32Array(bb.buffer.slice(bb.byteOffset + o, bb.byteOffset + o + nCh * 4))); o += nCh * 4; }
const label = new Uint8Array(bb.buffer.slice(bb.byteOffset + o, bb.byteOffset + o + n)); o += n;
const split = new Uint8Array(bb.buffer.slice(bb.byteOffset + o, bb.byteOffset + o + n)); o += n;

const cbuf = readFileSync(path.join(assets, 'connectome.bin'));
const conn = parseConnectome(cbuf.buffer.slice(cbuf.byteOffset, cbuf.byteOffset + cbuf.byteLength));
const meta = JSON.parse(readFileSync(path.join(assets, 'connectome.json'), 'utf8'));

const brain = new Brain(conn, meta, CLASSES.length);
const gain = new Float32Array(nCh);
for (let ch = 0; ch < nCh; ch++) {
  const v = [];
  for (let i = 0; i < n; i++) if (!split[i]) v.push(F[i][ch]);
  v.sort((a, b) => a - b);
  gain[ch] = 12 / Math.max(v[(v.length * 0.75) | 0], 1e-3);
}
brain.setGain(gain);

let codes = F.map(f => brain.encode(f));
const byClass = CLASSES.map((_, c) => [...F.keys()].filter(i => !split[i] && label[i] === c));
const test = [...F.keys()].filter(i => split[i]);

function score() {
  const cm = Array.from({ length: 5 }, () => new Int32Array(5));
  for (const i of test) {
    brain.loadCode(codes[i]);
    const e = brain.evidence();
    let g = 0;
    for (let k = 1; k < 5; k++) if (e[k] > e[g]) g = k;
    cm[label[i]][g]++;
  }
  let bal = 0, acc = 0, tot = 0;
  const recall = [];
  for (let c = 0; c < 5; c++) {
    const row = cm[c].reduce((a, b) => a + b, 0);
    recall.push(row ? cm[c][c] / row : 0);
    bal += recall[c]; acc += cm[c][c]; tot += row;
  }
  return { bal: bal / 5, acc: acc / tot, recall, cm };
}

function run(mode, seed) {
  brain.reset();
  if (mode === 'rewired') { brain.shuffleKcToMbon(seed * 31 + 7); codes = F.map(f => brain.encode(f)); }
  let s = seed >>> 0 || 1;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  if (mode !== 'frozen') {
    for (let t = 0; t < PLAN; t++) {
      const c = t % 5, pool = byClass[c];
      brain.loadCode(codes[pool[(rnd() * pool.length) | 0]]);
      brain.learn(mode === 'shuffled' ? (rnd() * 5) | 0 : c, ETA0 * Math.pow(ETA_DECAY, t / PLAN));
    }
  }
  return score();   // the caller restores the wiring and re-encodes
}

const MODES = [
  ['trained', 'the fly, as wired'],
  ['frozen', 'dopamine switched off'],
  ['shuffled', 'labels shuffled'],
  ['rewired', 'KC->MBON wiring shuffled'],
];
console.log(`${n} crops (${test.length} held out from ${CLASSES.length} classes), ` +
  `${PLAN} trials, ${SEEDS} seeds, brain: ${brain.nK} KC / ${brain.nM} MBON\n`);
console.log('condition                     balanced acc     ' + CLASSES.map(c => c.padStart(10)).join(''));
const keepIdx = Uint8Array.from(brain.mIdx), keepMW = Float32Array.from(brain.mW),
  keepBase = Float32Array.from(brain.base);
for (const [mode, name] of MODES) {
  const bals = [], recs = [];
  for (let s = 1; s <= SEEDS; s++) {
    const r = run(mode, s);
    bals.push(r.bal); recs.push(r.recall);
    brain.mIdx.set(keepIdx); brain.mW.set(keepMW); brain.base.set(keepBase);
    if (mode === 'rewired') codes = F.map(f => brain.encode(f));
  }
  const m = a => a.reduce((x, y) => x + y, 0) / a.length;
  const sd = a => Math.sqrt(m(a.map(v => (v - m(a)) ** 2)));
  const rec = CLASSES.map((_, c) => m(recs.map(r => r[c])));
  console.log(name.padEnd(30) +
    (m(bals) * 100).toFixed(1).padStart(6) + '% ±' + (sd(bals) * 100).toFixed(1).padEnd(6) +
    rec.map(v => (v * 100).toFixed(1).padStart(10)).join(''));
}
console.log('\nchance is 20.0%');
