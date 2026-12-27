// The page: unpack the connectome, build the brain, train it live, show what happens.

const CLASSES = ['signature', 'initials', 'date', 'redaction', 'print'];
const NICE = ['Signature', 'Initials', 'Date', 'Redaction', 'Printed text'];
const COL = ['#c8135f', '#0b7d70', '#b06a00', '#5a4ad1', '#8a8578'];
const PLAN = 16000;          // conditioning trials in a full run
const ETA0 = 0.3, ETA_DECAY = 0.15;

const $ = s => document.querySelector(s);
const el = (tag, cls, html) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (html != null) n.innerHTML = html;
  return n;
};
const pct = v => (100 * v).toFixed(1) + '%';

let BR, CROPS, PAGES, META;
let running = false, speed = 5, curve = [], lastEval = null, recent = [];

// ---------------------------------------------------------------- unpacking
async function gunzip(b64) {
  const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const ds = new DecompressionStream('gzip');
  const buf = await new Response(new Blob([bin]).stream().pipeThrough(ds)).arrayBuffer();
  return buf;
}
const dec = new TextDecoder();

async function imageData(b64) {
  const img = new Image();
  img.src = 'data:image/png;base64,' + b64;
  await img.decode();
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, c.width, c.height).data;
  const gray = new Uint8Array(c.width * c.height);
  for (let i = 0; i < gray.length; i++) gray[i] = d[i * 4];
  return { gray, w: c.width, h: c.height };
}

function note(msg, frac) {
  $('#loadmsg').textContent = msg;
  if (frac) $('#loadbar').style.width = (frac * 100).toFixed(0) + '%';
}

async function boot() {
  note('reading the connectome', .1);
  const connBuf = await gunzip(ASSETS.connectome);
  META = JSON.parse(dec.decode(await gunzip(ASSETS.meta)));
  const conn = parseConnectome(connBuf);
  BR = new Brain(conn, META, CLASSES.length);

  note('cutting marks out of the documents', .3);
  const sheet = await imageData(ASSETS.crops);
  const cj = JSON.parse(dec.decode(await gunzip(ASSETS.cropMeta)));
  const n = cj.label.length, px = [];
  for (let i = 0; i < n; i++) {
    const r = (i / cj.cols) | 0, c = i % cj.cols, out = new Uint8Array(cj.w * cj.h);
    for (let y = 0; y < cj.h; y++)
      for (let x = 0; x < cj.w; x++)
        out[y * cj.w + x] = sheet.gray[(r * cj.h + y) * sheet.w + c * cj.w + x];
    px.push(out);
  }
  CROPS = { px, label: cj.label, split: cj.split, page: cj.page, n };

  note('smelling ' + n + ' marks', .5);
  const feat = [];
  for (let i = 0; i < n; i++) feat.push(features(px[i]));
  CROPS.feat = feat;

  // sensory gain: each channel is scaled by its own spread over the training marks.
  // No label is used, so this is sensory adaptation, not fitting.
  const gain = new Float32Array(56);
  for (let ch = 0; ch < 56; ch++) {
    const v = [];
    for (let i = 0; i < n; i++) if (CROPS.split[i] === 0) v.push(feat[i][ch]);
    v.sort((a, b) => a - b);
    gain[ch] = 12 / Math.max(v[(v.length * 0.75) | 0], 1e-3);
  }
  BR.setGain(gain);

  note('wiring ' + BR.nK + ' Kenyon cells', .72);
  CROPS.code = feat.map(f => BR.encode(f));

  note('loading documents', .9);
  PAGES = { img: await imageData(ASSETS.pages), meta: ASSETS.pageMeta };
  const geo = parseBrain3d(await gunzip(ASSETS.brain3d));
  const geoMeta = JSON.parse(dec.decode(await gunzip(ASSETS.brain3dMeta)));

  preview();
  buildHero(); buildControls(); buildResults(); buildScan(); buildDraw(); buildMethod();
  evaluate();
  buildStage(geo, geoMeta);
  $('#load').remove();
}

// ---------------------------------------------------------------- training
// the marks of one split (0 training, 1 held out), listed per class
function marksOf(split) {
  CROPS.lists = CROPS.lists || [];
  return CROPS.lists[split] = CROPS.lists[split] || CLASSES.map((_, c) =>
    [...Array(CROPS.n).keys()].filter(i => CROPS.split[i] === split && CROPS.label[i] === c));
}
const trainIdx = () => marksOf(0);

let seed = 12345;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);

function oneTrial(remember) {
  const by = trainIdx();
  const c = BR.trials % CLASSES.length;              // balanced conditioning
  const pool = by[c], i = pool[(rnd() * pool.length) | 0];
  BR.loadCode(CROPS.code[i]);
  const ev = Array.from(BR.evidence());
  let guess = 0;
  for (let k = 1; k < CLASSES.length; k++) if (ev[k] > ev[guess]) guess = k;
  // everything shown is what the brain did before it was corrected
  const drive = remember && Array.from(BR.driveBuf);
  const dan = Array.from(BR.learn(c, ETA0 * Math.pow(ETA_DECAY, Math.min(1, BR.trials / PLAN))));
  recent.push(guess === c ? 1 : 0);
  if (recent.length > 120) recent.shift();
  if (remember) last = { i, truth: c, guess, ev, dan, drive };
  return last;
}
let last = null;

// Show a mark without learning from it: what the desk does while training is
// off. The mark comes from a held-out document, so this is a test, not practice.
let previewN = 0;
function preview() {
  const c = previewN++ % CLASSES.length, pool = marksOf(1)[c];
  const i = pool[(Math.random() * pool.length) | 0];
  BR.loadCode(CROPS.code[i]);
  const ev = Array.from(BR.evidence());
  let guess = 0;
  for (let k = 1; k < CLASSES.length; k++) if (ev[k] > ev[guess]) guess = k;
  last = { i, truth: c, guess, ev, dan: null, drive: Array.from(BR.driveBuf) };
  return last;
}

function evaluate() {
  const cm = Array.from({ length: 5 }, () => new Int32Array(5));
  for (let i = 0; i < CROPS.n; i++) {
    if (CROPS.split[i] !== 1) continue;
    BR.loadCode(CROPS.code[i]);
    const ev = BR.evidence();
    let g = 0;
    for (let k = 1; k < 5; k++) if (ev[k] > ev[g]) g = k;
    cm[CROPS.label[i]][g]++;
  }
  let acc = 0, tot = 0, bal = 0;
  for (let c = 0; c < 5; c++) {
    const row = cm[c].reduce((a, b) => a + b, 0);
    acc += cm[c][c]; tot += row;
    bal += row ? cm[c][c] / row : 0;
  }
  lastEval = { cm, acc: acc / Math.max(tot, 1), bal: bal / 5, n: tot };
  return lastEval;
}

function setRunning(v) {
  if (v && BR.trials >= PLAN) resetBrain();
  const start = v && !running;
  running = v;
  const b = $('#bTrain');
  b.textContent = v ? 'Pause' : BR.trials >= PLAN ? 'Train again from zero' : BR.trials ? 'Keep training' : 'Train the fly';
  b.classList.toggle('on', v);
  if (start) {
    if (!curve.length) curve.push([0, evaluate().bal]);
    requestAnimationFrame(loop);
  }
}

function loop() {
  if (!running) return;
  const t0 = performance.now(), before = BR.trials;
  for (let n = 0; n < speed && BR.trials < PLAN && performance.now() - t0 < 12; n++) oneTrial(false);
  const done = BR.trials >= PLAN;
  if (done || ((BR.trials / 250) | 0) !== ((before / 250) | 0)) {
    evaluate(); curve.push([BR.trials, lastEval.bal]); redrawAll();
  }
  showProgress();
  if (done) { setRunning(false); sound.finish(); return; }
  requestAnimationFrame(loop);
}

function resetBrain() {
  setRunning(false);
  BR.reset();
  curve = []; recent = []; seed = 12345;
  evaluate(); preview(); redrawAll(); setRunning(false);
}

// --------------------------------------------- the stage: brain, desk, sound
// One palette, lit like a desk under a lamp, so the scene reads the same in a
// light and a dark page.
const PAL = {
  wall: '#141618', desk: '#4f3b2a', deskLine: 'rgba(0,0,0,.10)', deskEdge: '#38281b',
  lamp: 'rgba(255,238,195,.17)', lampOut: 'rgba(255,238,195,0)', paper: '#f6f1e6', sheetEdge: 'rgba(0,0,0,.25)',
  printLine: '#cdc7ba', dim: '#d5cdbf', stampWood: '#8a6243',
  flyBody: '#8a6436', flyBand: '#2a2118', flyThorax: '#5c4326', flyBristle: '#241c15',
  flyWing: '#e8f1f4', flyWingEdge: '#8fa6ae', flyVein: '#93a7ae', flyEye: '#bf2a1e', flyEyeHi: '#ff8468',
  flyLeg: '#2f2418', loupeRim: '#3e362e', loupeGlass: 'rgba(150,215,228,.30)',
};
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
// brighter versions of the class colours, for the dark stage
const GLOW = ['#ff3d8b', '#19d3b8', '#ffa42b', '#8f7dff', '#c9c2b2'].map(rgb);
const PINK = rgb('#ff3f92'), BLUE = rgb('#4f8dff'), TEAL = rgb('#2ff0d6'), AMBER = rgb('#ffb02e'), VIOLET = rgb('#8a5bff');

let desk, brain3d, danGroup, kcRow, deskT = 0, examined = 0, slow = 0, lastTs = 0, memoryView = false, memoryAt = 0;
const raster = [], sound = new Sound();
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

// When each step of a trial starts and how long its pulse takes, in seconds
// into the cycle. A real fly does all of this in a fraction of a second.
const BEAT = { PN: [0.60, 0.60], KC: [1.10, 0.85], MBON: [2.05, 0.60], DAN: [3.22, 0.60] };

function buildStage(geo, geoMeta) {
  $('#stage').innerHTML = `
  <div class="stage">
    <div class="brainbox">
      <canvas id="cBrain" tabindex="0" role="img" aria-label="Rotating 3-D view of the fly's mushroom body, lit by the current trial"></canvas>
      <div id="marks3d"></div>
      <div class="chips" id="kinds"></div>
      <div class="caption" id="cap"></div>
    </div>
    <div class="side">
      <canvas id="cDesk" role="img" aria-label="A drawn fly examines a mark and stamps its answer"></canvas>
      <ol class="steps" id="steps">
        <li><b>Glomeruli</b><span id="s0"></span></li><li><b>Kenyon cells</b><span id="s1"></span></li>
        <li><b>Output neurons</b><span id="s2"></span>
          <div class="voices">${CLASSES.map((_, c) => `<small>${NICE[c]}</small><u><i id="v${c}" style="background:rgb(${GLOW[c].map(v => v * 255 | 0)})"></i></u>`).join('')}</div></li><li><b>Dopamine</b><span id="s3"></span></li>
      </ol>
      <div class="rasterbox"><canvas id="cRaster" role="img" aria-label="Raster of Kenyon cell firing over the last trials"></canvas>
        <div class="tiny">Raster: each column is one mark, each point one Kenyon cell that fired. Column colour = what the mark really was.</div></div>
    </div>
    <div class="deck">
      <button id="bTrain" class="go">Train the fly</button>
      <button id="bStep">One trial</button>
      <button id="bReset">Forget everything</button>
      <button id="bSound" aria-pressed="false">Sound: off</button>
      <button id="bMemory" aria-pressed="false">Show memory</button>
      <label>speed <input id="sp" type="range" min="0" max="100" value="10"></label>
      <span class="mono" id="tcount"></span>
    </div>
    <div class="progress"><i id="prog"></i></div>
  </div>`;

  desk = new Desk($('#cDesk'), PAL);
  danGroup = geoMeta.dan.map(d => {                // a dopamine neuron belongs to the outputs it contacts most
    const n = new Float32Array(CLASSES.length);
    for (const [m, s] of d.to) n[BR.group[m]] += s;
    return n.indexOf(Math.max(...n));
  });
  const order = t => (t.startsWith('KCg') ? 0 : t.startsWith('KCap') || t.startsWith("KCa'") ? 1 : 2);
  kcRow = new Uint16Array(BR.nK);
  META.kcType.map((t, k) => [order(t), k]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).forEach(([, k], r) => { kcRow[k] = r; });
  try {
    brain3d = new Brain3D($('#cBrain'), geo, geoMeta);
    brain3d.auto = !calm;
    brain3d.kcX = new Float32Array(BR.nK);
    for (let i = 0; i < geo.nN; i++) if (geo.kind[i] === KIND.KC) brain3d.kcX[geo.index[i]] = geo.soma[i * 3];
    const xs = Array.from(brain3d.kcX).sort((a, b) => a - b), lo = xs[0], hi = xs[xs.length - 1];
    brain3d.kcX = brain3d.kcX.map(x => (x - lo) / (hi - lo) * 2 - 1);
    $('#marks3d').innerHTML = ['antennal lobe', 'calyx', 'lobes'].map(t => `<span>${t}</span>`).join('');
    const C = geoMeta.count;
    $('#kinds').innerHTML = [['PN', 'projection', BLUE], ['KC', 'Kenyon', PINK], ['MBON', 'output', TEAL], ['DAN', 'dopamine', AMBER], ['APL', 'APL', [.7, .7, .75]]]
      .map(([k, n, c]) => `<button aria-pressed="true" data-k="${KIND[k]}"><i style="background:rgb(${c.map(v => v * 255 | 0)})"></i>${C[k].toLocaleString('en-US')} ${n}</button>`).join('');
    $('#kinds').querySelectorAll('button').forEach(b => {
      b.onclick = () => { const k = +b.dataset.k, v = !brain3d.shown[k]; brain3d.shown[k] = v; b.setAttribute('aria-pressed', v); };
    });
  } catch (e) {
    $('#cap').textContent = 'The 3-D view is unavailable here (' + e.message + '). Everything else on the page works without it.';
  }

  $('#bTrain').onclick = () => setRunning(!running);
  $('#bStep').onclick = () => {
    setRunning(false); evaluate(); if (!curve.length) curve.push([0, lastEval.bal]);
    const L = oneTrial(true); evaluate(); curve.push([BR.trials, lastEval.bal]);
    setRunning(false); showTrial(L);
  };
  $('#bReset').onclick = () => { resetBrain(); showTrial(last); };
  $('#sp').oninput = e => { speed = Math.max(1, Math.round(400 * (e.target.value / 100) ** 2)); };
  $('#bSound').onclick = async () => {
    const on = await sound.toggle();
    $('#bSound').textContent = 'Sound: ' + (on ? 'on' : 'off'); $('#bSound').setAttribute('aria-pressed', on);
  };
  $('#bMemory').onclick = () => {
    memoryView = !memoryView; memoryAt = 0;
    $('#bMemory').textContent = memoryView ? 'Show activity' : 'Show memory'; $('#bMemory').setAttribute('aria-pressed', memoryView);
    if (!memoryView && last) lightBrain(last);
  };
  const fit = () => { desk.resize(); if (brain3d) brain3d.resize(); drawRaster(); };
  new ResizeObserver(fit).observe($('.stage'));
  // a scene nobody is looking at should not burn a core, or make a sound
  new IntersectionObserver(e => { desk.paused = !e[0].isIntersecting; }).observe($('.stage'));
  showTrial(last);
  requestAnimationFrame(frame);
}

// put one trial on the stage
function showTrial(L) {
  if (memoryView) memoryAt = 0; else lightBrain(L);
  desk.setTrial({ px: CROPS.px[L.i], truth: L.truth, guess: L.guess, names: NICE, colour: COL[L.guess] });
  desk.done = ++examined; desk.trialData = L; desk.cue = 0;
  raster.push(L); if (raster.length > 60) raster.shift();
  drawRaster(); redrawAll();
  const n = CROPS.code[L.i].idx.length, on = BR.pn(CROPS.feat[L.i]).filter(v => v > 1).length;
  $('#s0').textContent = `${on} of 56 above 1 Hz`;
  $('#s1').textContent = `${n} of ${BR.nK.toLocaleString('en-US')} fire`;
  $('#s2').textContent = BR.trials ? '…' : 'nothing learned yet';
  CLASSES.forEach((_, c) => { $('#v' + c).style.transform = 'scaleX(0)'; });
  $('#s3').textContent = L.dan ? '…' : 'off: this is a test';
}

// How much of a compartment's voice is left: 1 = as strong as before learning.
// Contrast is stretched, because learning moves the drive by tens of percent.
const loud = d => Math.max(0, Math.min(1, (d - 0.6) / 0.45)) ** 2;

// brightness of every neuron = the number the model computed for it
function lightBrain(L) {
  if (!brain3d) return;
  const pn = Float32Array.from(BR.pn(CROPS.feat[L.i])), { idx, val } = CROPS.code[L.i];
  const kc = new Float32Array(BR.nK), top = val.reduce((a, b) => Math.max(a, b), 1e-6);
  idx.forEach((k, i) => { kc[k] = 0.3 + 0.7 * val[i] / top; });
  brain3d.setState((kind, i) => {
    if (kind === KIND.PN) return [...BLUE, Math.sqrt(pn[i] / R_MAX)];
    if (kind === KIND.KC) return [...PINK, kc[i]];
    if (kind === KIND.MBON) return [...GLOW[BR.group[i]], loud(L.drive[BR.group[i]])];
    if (kind === KIND.DAN && L.dan) {
      const d = L.dan[danGroup[i]];                // above baseline amber, below it violet
      return [...(d > 0 ? AMBER : VIOLET), Math.min(1, Math.abs(d)) * (d > 0 ? 1 : 0.6)];
    }
    return [0, 0, 0, 0];
  });
}

// colour every Kenyon cell by the class it has come to stand for
function lightMemory() {
  const { cls, depth } = BR.memory();
  brain3d.setState((kind, i) => {
    if (kind === KIND.KC) return [...GLOW[cls[i]], Math.min(1, depth[i] / 0.7)];
    if (kind === KIND.MBON) return [...GLOW[BR.group[i]], 0.5];
    return [0, 0, 0, 0];
  });
}

const CAPTION = [
  'The mark becomes 56 numbers and enters where smells would: projection neurons carry it from the antennal lobe to the calyx.',
  'A few percent of the Kenyon cells fire. That small set, different for every mark, is the code. Each pulse runs down that cell\u2019s own traced axon.',
  'Output neurons sum their Kenyon cells. Learning weakens synapses, so the answer is the compartment that goes darkest. Each colour is one compartment.',
  'Dopamine = truth minus prediction. Amber: more than expected, weaken the active synapses. Violet: less, let them recover.',
];

function frame(ts) {
  requestAnimationFrame(frame);
  const dt = desk.paused ? 0 : Math.min(0.05, deskT ? (ts - deskT) / 1000 : 0.016);
  deskT = ts;
  if (desk.paused) return;
  if (desk.t >= CYCLE) showTrial(running ? oneTrial(true) : preview());
  desk.draw(dt);
  const t = desk.t, L = desk.trialData, cue = (n, at) => desk.cue === n && t >= at && ++desk.cue;
  if (cue(0, BEAT.KC[0])) {
    const { idx, val } = CROPS.code[L.i], top = Math.max(...val);
    sound.volley(Array.from(idx, (k, i) => ({ id: k, level: val[i] / top, type: META.kcType[k], pan: brain3d ? brain3d.kcX[k] : 0 })), BEAT.KC[1]);
  }
  if (cue(1, BEAT.MBON[0])) {
    sound.outputs(L.drive.map(loud), 1.0);
    L.drive.forEach((d, c) => { $('#v' + c).style.transform = `scaleX(${Math.min(1, d / 1.2)})`; });
    const ok = L.guess === L.truth;
    $('#s2').textContent = BR.trials ? `quietest: ${NICE[L.guess].toLowerCase()} ${ok ? '✓' : '✗ (really ' + NICE[L.truth].toLowerCase() + ')'}` : 'nothing learned yet: a blind guess';
  }
  if (cue(2, BEAT.DAN[0])) {
    sound.stamp();
    if (L.dan) { sound.dopamine(L.dan[L.truth]); $('#s3').textContent = `${L.dan[L.truth] >= 0 ? '+' : ''}${L.dan[L.truth].toFixed(2)} in ${NICE[L.truth].toLowerCase()}`; }
  }
  const step = t < BEAT.PN[0] ? -1 : t < BEAT.KC[0] ? 0 : t < BEAT.MBON[0] ? 1 : t < BEAT.DAN[0] || !L.dan ? 2 : 3;
  [...$('#steps').children].forEach((li, i) => li.classList.toggle('now', i === step));
  if (!brain3d) return;
  if (memoryView) {
    if (ts - memoryAt > 400) { memoryAt = ts; lightMemory(); }
    brain3d.front.fill(2); brain3d.hold.fill(0.75);
    brain3d.dim[KIND.KC] = 0.002;                 // its resting pink would read as 'signature'
    brain3d.gain = 0.014;                         // every cell is lit at once, so each is drawn fainter
    $('#cap').textContent = BR.trials
      ? 'Memory: each Kenyon cell takes the colour of the class whose synapses it has weakened most; brighter = weakened more. Look at the cell bodies, the dots.'
      : 'Memory is blank: every synapse still has the strength it started with. Train the fly and watch it fill in.';
  } else {
    const rest = phaseAt(t), fade = rest[0] === 'rest' ? 1 - rest[1] : 1;
    for (const k in BEAT) {
      brain3d.front[KIND[k]] = -0.3 + 1.6 * Math.max(0, Math.min(1, (t - BEAT[k][0]) / BEAT[k][1]));
      brain3d.hold[KIND[k]] = 0.55 * fade;
    }
    brain3d.gain = 0.2; brain3d.dim[KIND.KC] = 0.016;
    // earlier stages step back so that the current one can be seen
    if (step >= 1) brain3d.hold[KIND.PN] *= 0.5;
    if (step >= 2) brain3d.hold[KIND.KC] *= 0.22;
    if (step >= 2) brain3d.hold[KIND.MBON] *= 1.6;
    if (step === 3) brain3d.hold[KIND.DAN] *= 1.6;
    $('#cap').textContent = CAPTION[Math.max(0, step)];
  }
  // slow machine: give up sharpness before smoothness
  slow = ts - lastTs > 34 ? slow + 1 : Math.max(0, slow - 1); lastTs = ts;
  if (slow > 40 && brain3d.maxDpr > 0.6) { brain3d.maxDpr *= 0.75; slow = 0; brain3d.resize(); }
  brain3d.draw(dt);
  [brain3d.meta.pnSoma, brain3d.meta.calyx, brain3d.meta.lobes].forEach((p, i) => {
    const [x, y] = brain3d.project(p), s = $('#marks3d').children[i];
    s.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`;
  });
}

function drawRaster() {
  const cv = $('#cRaster'), dpr = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext('2d'), step = w / 60;
  g.scale(dpr, dpr);
  g.fillStyle = '#0b0c10'; g.fillRect(0, 0, w, h);
  raster.forEach((L, j) => {
    const x = w - (raster.length - j) * step;
    g.fillStyle = `rgb(${GLOW[L.truth].map(v => v * 255 | 0)})`;
    g.fillRect(x, h - 3, step - 1, 3);
    g.globalAlpha = 0.4;                          // overlaps add up, so density shows
    CROPS.code[L.i].idx.forEach(k => g.fillRect(x, kcRow[k] / BR.nK * (h - 7), step - 1, 1));
    g.globalAlpha = 1;
  });
}

function showProgress() {
  $('#tcount').textContent = BR.trials.toLocaleString('en-US') + ' / ' + PLAN.toLocaleString('en-US') + ' trials · unseen marks ' + pct(lastEval.bal);
  $('#prog').style.width = Math.min(100, BR.trials / PLAN * 100) + '%';
}

// ---------------------------------------------------------------- hero
function buildHero() {
  const h = $('#hero');
  h.style.gridTemplateColumns = '1fr';
  h.innerHTML = `
  <div class="panel pad" style="background:var(--panel);color:var(--ink)">
    <div style="display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));align-items:start">
      <div>
        <h3 class="lab">THIS TRIAL · the mark</h3>
        <canvas id="cCrop" width="192" height="64" style="width:100%;max-width:230px;image-rendering:pixelated;border:1px solid var(--line);margin-top:6px"></canvas>
        <div id="truth" class="mono" style="font-size:13px;margin-top:6px">&nbsp;</div>
      </div>
      <div>
        <h3 class="lab">56 GLOMERULI · what the nose reports</h3>
        <canvas id="cGlom" width="320" height="86" style="width:100%;margin-top:6px"></canvas>
        <div class="sub" id="gtxt">&nbsp;</div>
      </div>
      <div>
        <h3 class="lab">2 439 KENYON CELLS · <span id="sparse">&nbsp;</span></h3>
        <canvas id="cKC" width="320" height="86" style="width:100%;margin-top:6px"></canvas>
        <div class="sub">one square per real neuron; lit = fired for this mark</div>
      </div>
      <div>
        <h3 class="lab">5 COMPARTMENTS · output and dopamine</h3>
        <div id="comp" style="margin-top:6px"></div>
      </div>
    </div>
  </div>
  <div class="cols" style="margin-top:4px">
    <div class="panel pad"><div class="lab">HELD-OUT ACCURACY (balanced)</div><div class="big" id="kBal">—</div><div class="sub">chance is 20%; an ordinary linear classifier fitted to the same 56 channels reaches 88.5%</div></div>
    <div class="panel pad"><div class="lab">LAST 120 TRIALS</div><div class="big" id="kRecent">—</div><div class="sub">correct before dopamine arrived</div></div>
    <div class="panel pad"><div class="lab">CONNECTIONS CHANGED</div><div class="big" id="kSyn">—</div><div class="sub">of 31 197 Kenyon→output connections</div></div>
    <div class="panel pad"><div class="lab">LEARNING CURVE</div><canvas id="cCurve" width="300" height="76" style="width:100%;margin-top:4px"></canvas></div>
  </div>`;

  const c = $('#comp');
  c.innerHTML = CLASSES.map((_, i) => `
    <div style="display:grid;grid-template-columns:76px 1fr 44px;gap:6px;align-items:center;margin-bottom:5px">
      <span class="lab" style="color:${COL[i]}">${NICE[i]}</span>
      <span class="bar"><i id="d${i}" style="width:0%;background:${COL[i]}"></i></span>
      <span class="mono" style="font-size:11px" id="dv${i}">—</span>
    </div>`).join('') + '<div class="sub" id="verdict" style="margin-top:8px">&nbsp;</div>' +
    '<div class="sub" style="margin-top:6px">bar = how much this compartment&rsquo;s synapses have been weakened for this mark. The longest bar is the answer.</div>';
}

// ---------------------------------------------------------------- drawing
// getComputedStyle hands back the literal light-dark(...) token for a custom
// property, which canvas cannot use, so resolve it through a probe element.
const probe = el('span');
probe.style.cssText = 'position:absolute;visibility:hidden';
document.body.appendChild(probe);
const varCache = new Map();
function cssVar(n) {
  const key = n + (document.documentElement.dataset.theme || '') +
    (matchMedia('(prefers-color-scheme: dark)').matches ? 'd' : 'l');
  if (varCache.has(key)) return varCache.get(key);
  probe.style.color = `var(${n})`;
  const v = getComputedStyle(probe).color;
  varCache.set(key, v);
  return v;
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { varCache.clear(); redrawAll(); });

function drawCrop() {
  const cv = $('#cCrop'), g = cv.getContext('2d');
  g.fillStyle = cssVar('--paper'); g.fillRect(0, 0, cv.width, cv.height);
  if (!last) return;
  const px = CROPS.px[last.i], im = g.createImageData(96, 32);
  for (let i = 0; i < px.length; i++) {
    im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = px[i];
    im.data[i * 4 + 3] = 255;
  }
  const t = document.createElement('canvas'); t.width = 96; t.height = 32;
  t.getContext('2d').putImageData(im, 0, 0);
  g.imageSmoothingEnabled = false;
  g.drawImage(t, 0, 0, cv.width, cv.height);
  const ok = last.guess === last.truth;
  $('#truth').innerHTML =
    `really: <b style="color:${COL[last.truth]}">${NICE[last.truth]}</b><br>` +
    `fly said: <b style="color:${COL[last.guess]}">${NICE[last.guess]}</b> ` +
    `<span style="color:${ok ? 'var(--teal)' : 'var(--accent)'}">${ok ? '✓' : '✗'}</span>`;
}

function drawGlom() {
  const cv = $('#cGlom'), g = cv.getContext('2d'), W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);
  if (!last) return;
  BR.pn(CROPS.feat[last.i]);                       // this mark's rates, not the last one computed
  const n = 56, bw = W / n;
  let mx = 1;
  for (let i = 0; i < n; i++) mx = Math.max(mx, BR.pnRate[i]);
  for (let i = 0; i < n; i++) {
    const h = (BR.pnRate[i] / mx) * (H - 14);
    g.fillStyle = BR.pnRate[i] > 0 ? cssVar('--teal') : cssVar('--line');
    g.fillRect(i * bw, H - 12 - h, Math.max(1, bw - 1), Math.max(1, h));
  }
  g.fillStyle = cssVar('--dim'); g.font = '9px ui-monospace,monospace';
  g.fillText(META.glomeruli[0], 0, H - 2);
  g.fillText(META.glomeruli[55], W - 26, H - 2);
  let on = 0;
  for (let i = 0; i < n; i++) if (BR.pnRate[i] > 1) on++;
  $('#gtxt').textContent = on + ' of 56 channels above threshold';
}

function drawKC() {
  const cv = $('#cKC'), g = cv.getContext('2d'), W = cv.width, H = cv.height;
  g.fillStyle = cssVar('--paper'); g.fillRect(0, 0, W, H);
  const cols = 72, rows = Math.ceil(BR.nK / cols), sx = W / cols, sy = H / rows;
  g.fillStyle = cssVar('--line');
  for (let k = 0; k < BR.nK; k++)
    g.fillRect((k % cols) * sx, ((k / cols) | 0) * sy, Math.max(1, sx - .6), Math.max(1, sy - .6));
  if (!last) return;
  const { idx, val } = CROPS.code[last.i];         // this mark's code, not the last one computed
  const mx = val.reduce((a, b) => Math.max(a, b), 1e-6);
  g.fillStyle = cssVar('--accent');
  idx.forEach((k, i) => {
    g.globalAlpha = 0.35 + 0.65 * (val[i] / mx);
    g.fillRect((k % cols) * sx, ((k / cols) | 0) * sy, Math.max(1.2, sx - .4), Math.max(1.2, sy - .4));
  });
  g.globalAlpha = 1;
  $('#sparse').textContent = idx.length + ' firing (' + pct(idx.length / BR.nK) + ')';
}

function drawComp() {
  if (!last) return;
  for (let i = 0; i < 5; i++) {
    const v = Math.max(0, Math.min(1, last.ev[i] / 1.2));
    $('#d' + i).style.width = (v * 100).toFixed(1) + '%';
    $('#dv' + i).textContent = last.ev[i].toFixed(2);
    $('#dv' + i).style.color = last.dan && Math.abs(last.dan[i]) > .25 ? cssVar('--amber') : cssVar('--dim');
  }
  $('#verdict').innerHTML = last.dan
    ? `dopamine fired in the <b style="color:${COL[last.truth]}">${NICE[last.truth].toLowerCase()}</b> compartment`
    : 'a test on an unseen document: no dopamine, nothing learned';
}

function drawCurve() {
  const cv = $('#cCurve'), g = cv.getContext('2d'), W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = cssVar('--line'); g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, H * 0.8); g.lineTo(W, H * 0.8); g.stroke();   // chance
  g.fillStyle = cssVar('--dim'); g.font = '9px Inter'; g.fillText('20% chance', 2, H * 0.8 - 3);
  if (curve.length < 2) return;
  g.strokeStyle = cssVar('--accent'); g.lineWidth = 2; g.beginPath();
  curve.forEach(([t, v], i) => {
    const x = (t / PLAN) * W, y = H - (v / 1.0) * H;
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
}

function redrawAll() {
  drawCrop(); drawGlom(); drawKC(); drawComp(); drawCurve();
  $('#kBal').textContent = lastEval ? pct(lastEval.bal) : '—';
  $('#kRecent').textContent = recent.length > 20
    ? pct(recent.reduce((a, b) => a + b, 0) / recent.length) : '—';
  let changed = 0;
  for (let i = 0; i < BR.w.length; i++) if (Math.abs(BR.w[i] - 1) > 0.02) changed++;
  $('#kSyn').textContent = changed.toLocaleString('en-US');
  showProgress();
  if (resultsLive) drawResults();
}

// ---------------------------------------------------------------- controls
const RUNS = [
  { key: 'real', name: 'The fly, as wired', sub: 'real connectome, real labels, dopamine on' },
  { key: 'noplast', name: 'Dopamine switched off', sub: 'same brain, synapses frozen' },
  { key: 'shuffled', name: 'Labels shuffled', sub: 'same brain, teaching signal made meaningless' },
  { key: 'rewired', name: 'Wiring shuffled', sub: 'same synapse counts, dealt to the wrong partners' },
];

function buildControls() {
  const box = $('#controls');
  box.className = 'panel';
  box.innerHTML = `<div class="scroll"><table id="ctab"><thead><tr>
      <th>Run</th><th>Balanced accuracy</th><th>Signature recall</th><th>Initials recall</th><th></th>
    </tr></thead><tbody>${RUNS.map(r => `<tr id="r_${r.key}">
      <td><b>${r.name}</b><div class="sub">${r.sub}</div></td>
      <td class="mono" data-f="bal">—</td><td class="mono" data-f="s">—</td>
      <td class="mono" data-f="i">—</td>
      <td><button data-run="${r.key}">run</button></td></tr>`).join('')}</tbody></table></div>
    <div class="pad sub" id="ctrlnote">Each run trains from scratch for ${PLAN.toLocaleString('en-US')} trials and takes a few seconds.</div>`;
  box.insertAdjacentHTML('afterend', `<p class="note" style="margin-top:14px;max-width:68ch">
    The last row is the honest surprise, and it is worth saying out loud: shuffling who connects to whom,
    while keeping every synapse count, costs almost nothing. The fly's exact wiring is not what makes this
    work &mdash; a sparse, high-dimensional expansion plus a local dopamine rule is. That matches what
    theorists have long argued about this circuit: the connections from projection neurons to Kenyon cells
    are close to random in the animal too. The two rows above it are where the learning shows: with dopamine off, or with
    the teaching signal scrambled, accuracy stays around chance.</p>`);
  box.querySelectorAll('button[data-run]').forEach(b => {
    b.onclick = () => runControl(b.dataset.run, b);
  });
}

function runControl(key, btn) {
  setRunning(false);
  btn.disabled = true; btn.textContent = '…';
  setTimeout(() => {
    const keepW = Float32Array.from(BR.w), keepT = BR.trials, keepIdx = Uint8Array.from(BR.mIdx),
      keepMW = Float32Array.from(BR.mW), keepBase = Float32Array.from(BR.base),
      keepCode = CROPS.code;
    BR.reset();
    if (key === 'rewired') { BR.shuffleKcToMbon(7); CROPS.code = CROPS.feat.map(f => BR.encode(f)); }
    const by = trainIdx();
    let s2 = 999;
    const r2 = () => ((s2 = (s2 * 1664525 + 1013904223) >>> 0) / 4294967296);
    if (key !== 'noplast') {
      for (let t = 0; t < PLAN; t++) {
        const c = t % 5, pool = by[c], i = pool[(r2() * pool.length) | 0];
        BR.loadCode(CROPS.code[i]);
        BR.learn(key === 'shuffled' ? (r2() * 5) | 0 : c, ETA0 * Math.pow(ETA_DECAY, t / PLAN));
      }
    }
    const ev = evaluate();
    const row = $('#r_' + key);
    row.querySelector('[data-f=bal]').textContent = pct(ev.bal);
    row.querySelector('[data-f=s]').textContent = pct(ev.cm[0][0] / Math.max(1, ev.cm[0].reduce((a, b) => a + b, 0)));
    row.querySelector('[data-f=i]').textContent = pct(ev.cm[1][1] / Math.max(1, ev.cm[1].reduce((a, b) => a + b, 0)));
    row.style.background = key === 'real' ? 'color-mix(in srgb, var(--accent) 7%, transparent)' : '';
    // put the live brain back exactly as it was
    BR.mIdx.set(keepIdx); BR.mW.set(keepMW); BR.base.set(keepBase);
    BR.w.set(keepW); BR.trials = keepT; CROPS.code = keepCode;
    evaluate(); redrawAll();
    btn.disabled = false; btn.textContent = 'run';
  }, 30);
}

// ---------------------------------------------------------------- results
let resultsLive = false;
function buildResults() {
  $('#results').innerHTML = `
    <div class="panel pad" style="grid-column:span 2;min-width:min(100%,320px)">
      <div class="lab">CONFUSION MATRIX · rows are the truth</div>
      <div class="scroll"><table id="cm"></table></div>
    </div>
    <div class="panel pad">
      <div class="lab">RECALL PER CLASS</div>
      <div id="recall" style="margin-top:8px"></div>
    </div>`;
  resultsLive = true;
}

function drawResults() {
  if (!lastEval) return;
  const { cm } = lastEval;
  $('#cm').innerHTML = `<thead><tr><th></th>${NICE.map(n => `<th>${n}</th>`).join('')}<th>recall</th></tr></thead>
  <tbody>${cm.map((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0);
    return `<tr><th style="color:${COL[i]}">${NICE[i]}</th>${Array.from(row, (v, j) => {
      const a = tot ? v / tot : 0;
      return `<td class="mono" style="background:color-mix(in srgb, ${COL[i]} ${(a * 70).toFixed(0)}%, transparent)">${v}</td>`;
    }).join('')}<td class="mono"><b>${tot ? pct(row[i] / tot) : '—'}</b></td></tr>`;
  }).join('')}</tbody>`;
  $('#recall').innerHTML = cm.map((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0), v = tot ? row[i] / tot : 0;
    return `<div style="margin-bottom:9px"><div class="sub" style="display:flex;justify-content:space-between">
      <span>${NICE[i]}</span><span class="mono">${pct(v)}</span></div>
      <span class="bar"><i style="width:${(v * 100).toFixed(1)}%;background:${COL[i]}"></i></span></div>`;
  }).join('');
}

// ---------------------------------------------------------------- page scan
function buildScan() {
  const box = $('#scan');
  box.innerHTML = `<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px">
      ${PAGES.meta.pages.map((p, i) => `<button data-pg="${i}">Document ${i + 1}</button>`).join('')}
      <span style="flex:1"></span><span class="sub" id="scanmsg"></span></div>
    <div class="panel" style="overflow:auto;max-height:78vh"><canvas id="cPage" style="width:100%"></canvas></div>
    <div class="sub" style="margin-top:8px">Boxes are the fly's answers. A dashed box is a mark the annotators labelled that the blob finder missed or merged.</div>`;
  box.querySelectorAll('button[data-pg]').forEach(b => b.onclick = () => scanPage(+b.dataset.pg, b));
  scanPage(0);
}

function scanPage(k, btn) {
  if (btn) {
    $('#scan').querySelectorAll('button[data-pg]').forEach(b => b.classList.remove('on'));
    btn.classList.add('on');
  }
  const p = PAGES.meta.pages[k], W = p.w, H = p.h;
  const gray = new Uint8Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) gray[y * W + x] = PAGES.img.gray[y * PAGES.img.w + p.x + x];
  const cv = $('#cPage'); cv.width = W; cv.height = H;
  const g = cv.getContext('2d');
  const im = g.createImageData(W, H);
  for (let i = 0; i < gray.length; i++) {
    im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = gray[i];
    im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  const cand = boxes(gray, W, H);
  let found = 0;
  g.lineWidth = Math.max(2, W / 500);
  g.font = `600 ${Math.max(13, W / 70)}px Inter,sans-serif`;
  for (const b of cand) {
    const px = crop(gray, W, H, b);
    const c = BR.classify(features(px));
    if (c === 4) continue;                       // printed text: say nothing
    found++;
    g.strokeStyle = COL[c]; g.strokeRect(b[0], b[1], b[2], b[3]);
    const label = NICE[c], tw = g.measureText(label).width + 10;
    g.fillStyle = COL[c];
    g.fillRect(b[0], Math.max(0, b[1] - 20 - W / 700), tw, 19 + W / 700);
    g.fillStyle = '#fff';
    g.fillText(label, b[0] + 5, Math.max(14, b[1] - 7));
  }
  g.setLineDash([7, 5]); g.lineWidth = Math.max(1, W / 900); g.strokeStyle = cssVar('--dim');
  for (const t of p.boxes) g.strokeRect(t[1], t[2], t[3], t[4]);
  g.setLineDash([]);
  const truth = p.boxes.filter(b => b[0] !== 3).length;
  $('#scanmsg').textContent = `${cand.length} ink blobs found · ${found} called a handwritten mark · ${truth} annotated by hand`;
}

// ---------------------------------------------------------------- draw your own
function buildDraw() {
  const box = $('#draw');
  box.innerHTML = `<div class="cols">
    <div>
      <canvas id="cDraw" width="640" height="200" style="width:100%;background:#fff;border:1px solid var(--line);border-radius:3px;touch-action:none;cursor:crosshair"></canvas>
      <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap">
        <button id="bClear">Clear</button><button id="bAsk" class="go">Ask the fly</button>
      </div>
    </div>
    <div class="panel pad">
      <div class="lab">THE FLY SAYS</div>
      <div class="big" id="drawAns" style="margin:6px 0">—</div>
      <div id="drawBars"></div>
      <div class="sub" style="margin-top:10px">Train the fly first, or it has nothing to say.</div>
    </div></div>`;
  const cv = $('#cDraw'), g = cv.getContext('2d');
  g.lineWidth = 3; g.lineCap = 'round'; g.lineJoin = 'round'; g.strokeStyle = '#000';
  let drawing = false;
  const pos = e => {
    const r = cv.getBoundingClientRect();
    return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height];
  };
  cv.addEventListener('pointerdown', e => {
    drawing = true; cv.setPointerCapture(e.pointerId);
    const [x, y] = pos(e); g.beginPath(); g.moveTo(x, y);
  });
  cv.addEventListener('pointermove', e => {
    if (!drawing) return;
    const [x, y] = pos(e); g.lineTo(x, y); g.stroke();
  });
  cv.addEventListener('pointerup', () => { drawing = false; askFly(); });
  $('#bClear').onclick = () => { g.clearRect(0, 0, cv.width, cv.height); $('#drawAns').textContent = '—'; $('#drawBars').innerHTML = ''; };
  $('#bAsk').onclick = askFly;
}

function askFly() {
  const cv = $('#cDraw'), W = cv.width, H = cv.height;
  const d = cv.getContext('2d').getImageData(0, 0, W, H).data;
  const gray = new Uint8Array(W * H);
  let any = false;
  for (let i = 0; i < gray.length; i++) {
    const a = d[i * 4 + 3];
    gray[i] = a > 40 ? 0 : 255;
    if (a > 40) any = true;
  }
  if (!any) return;
  let x0 = W, x1 = 0, y0 = H, y1 = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (!gray[y * W + x]) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const px = crop(gray, W, H, [x0, y0, x1 - x0 + 1, y1 - y0 + 1]);
  BR.code(features(px));
  const ev = Array.from(BR.evidence());
  let g = 0;
  for (let k = 1; k < 5; k++) if (ev[k] > ev[g]) g = k;
  $('#drawAns').textContent = BR.trials ? NICE[g] : 'nothing yet';
  $('#drawAns').style.color = COL[g];
  const mx = Math.max(...ev.map(Math.abs), .2);
  $('#drawBars').innerHTML = ev.map((v, i) =>
    `<div style="display:grid;grid-template-columns:84px 1fr 44px;gap:6px;align-items:center;margin-bottom:4px">
      <span class="lab">${NICE[i]}</span>
      <span class="bar"><i style="width:${Math.max(0, v / mx * 100).toFixed(0)}%;background:${COL[i]}"></i></span>
      <span class="mono" style="font-size:11px">${v.toFixed(2)}</span></div>`).join('');
}

// ---------------------------------------------------------------- method
function buildMethod() {
  $('#method').innerHTML = `
  <h2>How this works, and what it is not</h2>
  <div class="cols" style="margin-top:14px;align-items:start">
    <div>
      <h3 style="color:var(--accent);margin-bottom:6px">The wiring is measured</h3>
      <p class="sub">Every connection comes from FlyWire FAFB v783, the proofread electron-microscope reconstruction of an adult female fly brain, with cell types from Schlegel et al. (2024). This page holds one mushroom body: ${META.nK.toLocaleString('en-US')} Kenyon cells, ${META.nM} output neurons, ${META.nPK.toLocaleString('en-US')} glomerulus→Kenyon connections and ${META.synapses.toLocaleString('en-US')} Kenyon→output synapses, plus the APL neuron's feedback. No connection was invented. What was selected: Kenyon cells with input from uniglomerular projection neurons, and output neurons receiving at least 100 synapses from them.</p>
    </div>
    <div>
      <h3 style="color:var(--accent);margin-bottom:6px">The learning rule is local</h3>
      <p class="sub">A synapse changes only when its own Kenyon cell is active and the dopaminergic neuron of its own compartment fires. Dopamine is what the teaching signal says minus what the input already predicts, so an association stops growing once it is learned, and a compartment whose expected signal fails to arrive recovers. That subtraction is computed directly here, not routed through the feedback synapses that carry it in the animal, and which compartment stands for which class is our assignment. There is no gradient, no backward pass and no optimiser anywhere in this page.</p>
    </div>
    <div>
      <h3 style="color:var(--accent);margin-bottom:6px">The front end is not learned</h3>
      <p class="sub">A fly cannot read, and it has no retina for documents. Each ink mark is turned into 56 fixed numbers — stroke orientation, thickness, how the ink breaks into pieces, how regular the gaps are — which enter the brain where the 56 glomeruli would. Those filters are the same for every class and never see a label. All of the learning is in the synapses.</p>
    </div>
    <div>
      <h3 style="color:var(--accent);margin-bottom:6px">What it cannot do</h3>
      <p class="sub">It tells a kind of mark from another kind. It does not say whose signature it is, and it cannot tell a forgery from a genuine hand. It was trained on one public collection of American documents, mostly tobacco litigation, government leases and cheques. Treat it as a demonstration of a learning circuit, not as a document-control tool.</p>
    </div>
  </div>
  <p class="sub" style="margin-top:18px;opacity:.75">Documents: SignverOD (Dibia 2022, Apache-2.0), built from Tobacco800, NIST Special Database 2, GSA lease documents and a bank-cheque set. Connectome: Dorkenwald et al. and Schlegel et al., Nature (2024). Divisive normalisation at the antennal lobe follows Olsen &amp; Wilson (2010). The plasticity rule follows the compartment-specific dopamine-gated depression described by Hige et al. (2015), Cohn et al. (2015) and Aso &amp; Rubin (2016).</p>`;
}

boot();
