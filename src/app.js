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

let BR, CROPS, PAGES, SKEL, META;
let running = false, speed = 120, curve = [], lastEval = null, recent = [];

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
  SKEL = JSON.parse(dec.decode(await gunzip(ASSETS.skeleton)));

  preview();
  buildDesk();
  buildHero(); buildControls(); buildResults(); buildScan(); buildDraw(); buildAnat(); buildMethod();
  evaluate(); redrawAll();
  $('#load').remove();
}

// ---------------------------------------------------------------- training
function trainIdx() {
  if (!CROPS.byClass) {
    CROPS.byClass = CLASSES.map((_, c) =>
      [...Array(CROPS.n).keys()].filter(i => CROPS.split[i] === 0 && CROPS.label[i] === c));
  }
  return CROPS.byClass;
}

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
  const dan = Array.from(BR.learn(c, ETA0 * Math.pow(ETA_DECAY, Math.min(1, BR.trials / PLAN))));
  recent.push(guess === c ? 1 : 0);
  if (recent.length > 120) recent.shift();
  if (remember) last = { i, truth: c, guess, ev, dan, drive: Array.from(BR.driveBuf) };
  return last;
}
let last = null;

// Show one mark without learning from it, so the panel is never blank and the
// desk keeps working while training is paused. Its own counter, because
// BR.trials does not move when nothing is being learned.
let previewN = 2;
function preview() {
  const by = trainIdx(), c = previewN++ % CLASSES.length, pool = by[c];
  const i = pool[(rnd() * pool.length) | 0];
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

function loop() {
  if (!running) return;
  const t0 = performance.now();
  let did = 0;
  while (did < speed && performance.now() - t0 < 12) { oneTrial(did === speed - 1 || did === 0); did++; }
  if (BR.trials % 250 < speed) { evaluate(); curve.push([BR.trials, lastEval.bal]); }
  redrawAll();
  if (BR.trials >= PLAN) { running = false; evaluate(); curve.push([BR.trials, lastEval.bal]); redrawAll(); }
  requestAnimationFrame(loop);
}

function resetBrain(rewire) {
  running = false;
  BR.reset();
  if (rewire) { BR.shuffleKcToMbon(7); CROPS.code = CROPS.feat.map(f => BR.encode(f)); }
  curve = []; recent = []; last = null; seed = 12345;
  evaluate(); redrawAll();
}

// ------------------------------------------------------- the fly at its desk
// One palette, lit like a desk under a lamp, so the scene reads the same in a
// light and a dark page.
const PAL = {
  wall: '#141618', desk: '#4f3b2a', deskLine: 'rgba(0,0,0,.10)', deskEdge: '#38281b',
  lamp: 'rgba(255,238,195,.17)', lampOut: 'rgba(255,238,195,0)', paper: '#f6f1e6', sheetEdge: 'rgba(0,0,0,.25)',
  printLine: '#cdc7ba', trayLine: '#8d826f', dim: '#9a9184', stampWood: '#6b4b31',
  flyBody: '#8a6436', flyBand: '#2a2118', flyThorax: '#5c4326', flyBristle: '#241c15',
  flyWing: '#e8f1f4', flyWingEdge: '#8fa6ae', flyVein: '#93a7ae', flyEye: '#bf2a1e', flyEyeHi: '#ff8468',
  flyLeg: '#2f2418', loupeRim: '#3e362e', loupeGlass: 'rgba(150,215,228,.30)',
  brainBg: '#101113', skKC: '#482234', skMBON: '#11403b', skPN: '#1c3357',
  skDAN: '#4a3312', skAPL: '#34312d',
  kcOff: '#3b3431', kcOn: '#ff2d87', mbonOff: '#2c6a64', mbonOn: '#23e6cd',
  danOn: '#ffb01f',
};
let desk, brainView, deskT = 0, deskExamined = 0;

function buildDesk() {
  $('#desk').innerHTML = `
  <div class="panel" style="overflow:hidden">
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr))">
      <div style="position:relative;line-height:0">
        <canvas id="cDesk" style="width:100%;display:block"></canvas>
        <span class="lab" style="position:absolute;left:12px;bottom:10px;color:#e8e2d6;line-height:1.3;background:rgba(14,13,12,.62);padding:4px 8px;border-radius:3px">THE DESK</span>
      </div>
      <div style="position:relative;line-height:0;border-left:1px solid var(--line)">
        <canvas id="cBrain" style="width:100%;display:block"></canvas>
        <span class="lab" style="position:absolute;left:12px;top:10px;color:#e8e2d6;line-height:1.3;background:rgba(14,13,12,.62);padding:4px 8px;border-radius:3px">ITS BRAIN, THIS INSTANT</span>
      </div>
    </div>
  </div>
  <p class="sub" style="margin-top:10px;max-width:72ch">Every dot on the right is one real neuron at its measured position in the
  connectome: 2&thinsp;439 Kenyon cells, the 53 output neurons in teal, the dopaminergic neurons flashing amber as the
  answer is marked. The lit cells are the ones that actually fired for the mark under the loupe. Nothing in this scene is
  scripted &mdash; press <b>Train the fly</b> below and the stamps start coming out right.</p>`;

  desk = new Desk($('#cDesk'), PAL);
  brainView = new BrainView($('#cBrain'), SKEL, PAL, desk.W / desk.H);
  addEventListener('resize', () => { desk.resize(); brainView.resize(); });
  // a scene nobody is looking at should not burn a core
  new IntersectionObserver(e => { desk.paused = !e[0].isIntersecting; },
                           { threshold: 0 }).observe($('#desk'));
  requestAnimationFrame(deskFrame);
}

function nextDeskTrial() {
  const L = running ? oneTrial(true) : preview();
  if (!L) return;
  desk.setTrial({ px: CROPS.px[L.i], truth: L.truth, guess: L.guess,
                  names: NICE, colour: COL[L.guess] });
  desk.stamped = false;
  deskExamined++;
  desk.done = deskExamined;
  brainView.fire(BR, L.guess, 0);
}

function deskFrame(ts) {
  const dt = desk.paused ? 0 : Math.min(0.05, deskT ? (ts - deskT) / 1000 : 0.016);
  deskT = ts;
  if (!desk.paused && (!desk.trial || desk.t >= CYCLE)) nextDeskTrial();
  if (!desk.stamped && phaseAt(desk.t)[0] === 'stamp') {
    desk.stamped = true;
    brainView.danFlash = 1;                       // the teaching signal arrives
    brainView.hold = false;                       // and the code may fade now
    desk.stack.unshift({ colour: desk.trial.colour });
    if (desk.stack.length > 7) desk.stack.pop();
  }
  desk.draw(dt);
  brainView.draw(dt);
  requestAnimationFrame(deskFrame);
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
        <div class="sub">each dot is one real neuron; lit = firing now</div>
      </div>
      <div>
        <h3 class="lab">5 COMPARTMENTS · output and dopamine</h3>
        <div id="comp" style="margin-top:6px"></div>
      </div>
    </div>
    <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:16px;padding-top:14px;border-top:1px solid var(--line)">
      <button id="bTrain" class="go">Train the fly</button>
      <button id="bStep">One trial</button>
      <button id="bReset">Forget everything</button>
      <label class="sub" style="display:flex;align-items:center;gap:8px">speed
        <input id="sp" type="range" min="1" max="400" value="120" style="width:120px"></label>
      <span style="flex:1"></span>
      <span class="sub mono" id="tcount"></span>
    </div>
  </div>
  <div class="cols" style="margin-top:4px">
    <div class="panel pad"><div class="lab">HELD-OUT ACCURACY (balanced)</div><div class="big" id="kBal">—</div><div class="sub">chance is 20%; best possible from these 56 channels, with a perfectly fitted linear readout, is 88.5%</div></div>
    <div class="panel pad"><div class="lab">LAST 120 TRIALS</div><div class="big" id="kRecent">—</div><div class="sub">correct before dopamine arrived</div></div>
    <div class="panel pad"><div class="lab">SYNAPSES CHANGED</div><div class="big" id="kSyn">—</div><div class="sub">of 31 197 Kenyon→output synapses</div></div>
    <div class="panel pad"><div class="lab">LEARNING CURVE</div><canvas id="cCurve" width="300" height="76" style="width:100%;margin-top:4px"></canvas></div>
  </div>`;

  $('#bTrain').onclick = () => {
    running = !running;
    $('#bTrain').textContent = running ? 'Pause' : (BR.trials ? 'Keep training' : 'Train the fly');
    $('#bTrain').classList.toggle('on', running);
    if (running) { if (!curve.length) curve.push([0, lastEval ? lastEval.bal : 0.2]); requestAnimationFrame(loop); }
  };
  $('#bStep').onclick = () => { oneTrial(true); evaluate(); curve.push([BR.trials, lastEval.bal]); redrawAll(); };
  $('#bReset').onclick = () => { resetBrain(false); $('#bTrain').textContent = 'Train the fly'; $('#bTrain').classList.remove('on'); };
  $('#sp').oninput = e => { speed = +e.target.value; };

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
  let mx = 1e-6;
  for (let i = 0; i < BR.nActive; i++) mx = Math.max(mx, BR.kcRate[BR.active[i]]);
  for (let i = 0; i < BR.nActive; i++) {
    const k = BR.active[i];
    g.globalAlpha = 0.35 + 0.65 * (BR.kcRate[k] / mx);
    g.fillStyle = cssVar('--accent');
    g.fillRect((k % cols) * sx, ((k / cols) | 0) * sy, Math.max(1.2, sx - .4), Math.max(1.2, sy - .4));
  }
  g.globalAlpha = 1;
  $('#sparse').textContent = BR.nActive ? BR.nActive + ' firing (' + pct(BR.nActive / BR.nK) + ')' : '';
}

function drawComp() {
  if (!last) return;
  for (let i = 0; i < 5; i++) {
    const v = Math.max(0, Math.min(1, last.ev[i] / 1.2));
    $('#d' + i).style.width = (v * 100).toFixed(1) + '%';
    $('#dv' + i).textContent = last.ev[i].toFixed(2);
    $('#dv' + i).style.color = last.dan && Math.abs(last.dan[i]) > .25 ? cssVar('--amber') : cssVar('--dim');
  }
  const ok = last.guess === last.truth;
  $('#verdict').innerHTML = last.dan
    ? `dopamine fired in the <b style="color:${COL[last.truth]}">${NICE[last.truth].toLowerCase()}</b> compartment`
    : 'no dopamine yet &mdash; press <b>Train the fly</b>';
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
  $('#tcount').textContent = BR.trials.toLocaleString('en-US') + ' / ' + PLAN.toLocaleString('en-US') + ' trials';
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
    are close to random in the animal too. The first two rows are where the real result sits: without
    dopamine, or without an honest teaching signal, there is no learning at all.</p>`);
  box.querySelectorAll('button[data-run]').forEach(b => {
    b.onclick = () => runControl(b.dataset.run, b);
  });
}

function runControl(key, btn) {
  running = false;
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

// ---------------------------------------------------------------- anatomy
function buildAnat() {
  const kinds = { KC: ['Kenyon cells', '#c8135f'], MBON: ['output neurons (MBON)', '#0b7d70'], PN: ['projection neurons', '#2a6fdb'], DAN: ['dopaminergic neurons', '#b06a00'], APL: ['APL, the inhibitory neuron', '#6d6a63'] };
  $('#anat').innerHTML = `<div class="panel" style="padding:10px"><canvas id="cAnat" style="width:100%"></canvas></div>
    <div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:10px">
    ${Object.entries(kinds).map(([k, [n, c]]) =>
    `<span class="sub"><span style="display:inline-block;width:11px;height:3px;background:${c};vertical-align:middle"></span> ${n}</span>`).join('')}
    </div>
    <p class="sub" style="max-width:66ch">${SKEL.cells.length} neurons of the ${META.side} mushroom body, drawn from their traced skeletons. The dense tangle is the calyx, where projection neurons hand odour signals to Kenyon cells; the long tract running away from it is the peduncle, and the lobes at its end are where the output neurons and the dopaminergic neurons meet the Kenyon cell axons. That meeting is where this page's learning happens.</p>`;
  const cv = $('#cAnat');
  const draw = () => {
    const wCss = cv.parentElement.clientWidth - 20, dpr = Math.min(2, devicePixelRatio || 1);
    const sc = wCss / SKEL.size[0], hCss = SKEL.size[1] * sc;
    cv.width = wCss * dpr; cv.height = hCss * dpr;
    cv.style.height = hCss + 'px';
    const g = cv.getContext('2d');
    g.setTransform(dpr * sc, 0, 0, dpr * sc, 0, 0);
    g.lineWidth = 1 / sc; g.lineJoin = 'round';
    for (const cell of SKEL.cells) {
      const kind = cell.tag.split(':')[0];
      g.strokeStyle = (kinds[kind] || ['', '#888'])[1];
      g.globalAlpha = kind === 'KC' ? .5 : .75;
      for (const line of cell.lines) {
        g.beginPath();
        line.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y));
        g.stroke();
      }
    }
    g.globalAlpha = 1;
  };
  draw();
  const ro = new ResizeObserver(draw); ro.observe(cv.parentElement);
}

// ---------------------------------------------------------------- method
function buildMethod() {
  $('#method').innerHTML = `
  <h2>How this works, and what it is not</h2>
  <div class="cols" style="margin-top:14px;align-items:start">
    <div>
      <h3 style="color:var(--accent);margin-bottom:6px">The wiring is measured</h3>
      <p class="sub">Every connection comes from FlyWire FAFB v783, the proofread electron-microscope reconstruction of an adult female fly brain, with cell types from Schlegel et al. (2024). This page holds one mushroom body: ${META.nK.toLocaleString('en-US')} Kenyon cells, ${META.nM} output neurons, ${META.nPK.toLocaleString('en-US')} projection-neuron claws and ${META.synapses.toLocaleString('en-US')} Kenyon→output synapses, plus the APL neuron's feedback. No connection was invented, added or pruned.</p>
    </div>
    <div>
      <h3 style="color:var(--accent);margin-bottom:6px">The learning rule is local</h3>
      <p class="sub">A synapse changes only when its own Kenyon cell is active and the dopaminergic neuron of its own compartment fires. Dopamine is what the teaching signal says minus what the input already predicts, so an association stops growing once it is learned, and a compartment whose expected signal fails to arrive recovers. There is no gradient, no backward pass and no optimiser anywhere in this page.</p>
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
