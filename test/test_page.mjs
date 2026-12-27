// Open the built page in a real browser, train the fly, check it learns.
// Run: node test/test_page.mjs [path/to/index.html] [outdir]
import { createRequire } from 'module';
import { fileURLToPath } from 'url';
import path from 'path';

// playwright may be installed globally rather than next to this file
const require = createRequire(import.meta.url);
let chromium;
for (const p of ['playwright', '/opt/node-tools/node_modules/playwright', 'playwright-core']) {
  try { ({ chromium } = require(p)); break; } catch (e) { /* try the next one */ }
}
if (!chromium) throw new Error('playwright not found; npm i -D playwright');

const here = path.dirname(fileURLToPath(import.meta.url));
const page_path = process.argv[2] || path.join(here, '..', 'index.html');
const outdir = process.argv[3] || '/tmp';

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 1000 }, deviceScaleFactor: 2 });
const errors = [];
page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
page.on('pageerror', e => errors.push('pageerror: ' + e.message));

const t0 = Date.now();
await page.goto('file://' + path.resolve(page_path));
try {
  await page.waitForSelector('#load', { state: 'detached', timeout: 40000 });
} catch (e) {
  console.log('the page never became ready, at: ' + await page.textContent('#loadmsg'));
  errors.forEach(x => console.log('  ' + x));
  process.exit(1);
}
console.log(`loaded and ready in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

const before = await page.evaluate(() => ({ bal: lastEval.bal, trials: BR.trials, nK: BR.nK, nM: BR.nM }));
console.log('untrained:', JSON.stringify(before));
if (Math.abs(before.bal - 0.2) > 0.02) throw new Error('an untrained brain should sit at chance');

// While training is off nothing may be learned and no dopamine may be shown.
const danLit = () => { let s = 0; for (let i = 0; i < brain3d.geo.nN; i++) if (brain3d.geo.kind[i] === KIND.DAN) s += brain3d.state[i * 4 + 3]; return s; };
const idle = await page.evaluate(`(() => {
  const lit = ${danLit};
  const w = BR.w.slice(); showTrial(preview());
  return { split: CROPS.split[last.i], dan: lit(), moved: BR.w.some((v, i) => v !== w[i]) };
})()`);
if (idle.split !== 1 || idle.dan !== 0 || idle.moved) throw new Error('testing must use unseen marks and leave the brain alone: ' + JSON.stringify(idle));

// While it learns, dopamine is lit, and what is lit is this trial's own code.
const learn = await page.evaluate(`(() => {
  const lit = ${danLit};
  const L = oneTrial(true); evaluate(); showTrial(L);
  const G = brain3d.geo, on = [];
  for (let i = 0; i < G.nN; i++) if (G.kind[i] === KIND.KC && brain3d.state[i * 4 + 3] > 0) on.push(G.index[i]);
  const want = Array.from(CROPS.code[L.i].idx).sort((a, b) => a - b);
  on.sort((a, b) => a - b);
  const out = { dan: lit(), same: on.length === want.length && on.every((v, i) => v === want[i]), n: on.length };
  resetBrain(); return out;
})()`);
if (!(learn.dan > 0) || !learn.same) throw new Error('the 3-D view does not match the trial: ' + JSON.stringify(learn));
console.log(`3-D view matches the trial (${learn.n} Kenyon cells lit); no dopamine while testing`);

const t1 = Date.now();
const trained = await page.evaluate(async () => {
  const by = trainIdx();
  let s = 999; const r = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let t = 0; t < PLAN; t++) {
    const c = t % 5, pool = by[c];
    BR.loadCode(CROPS.code[pool[(r() * pool.length) | 0]]);
    BR.learn(c, ETA0 * Math.pow(ETA_DECAY, t / PLAN));
  }
  const e = evaluate();
  return { bal: e.bal, acc: e.acc, n: e.n, recall: e.cm.map((row, i) => row[i] / row.reduce((a, b) => a + b, 0)) };
});
console.log(`trained ${ (await page.evaluate(() => BR.trials)).toLocaleString() } trials in ${((Date.now() - t1) / 1000).toFixed(1)}s`);
console.log('held-out balanced accuracy:', trained.bal.toFixed(3), ' plain accuracy:', trained.acc.toFixed(3));
console.log('recall per class:', trained.recall.map(v => v.toFixed(2)).join('  '));
if (trained.bal < 0.75) throw new Error('the trained fly should be well above 0.75 balanced');

// the page scan has to run on every document without throwing
const scan = await page.evaluate(() => {
  const out = [];
  for (let i = 0; i < PAGES.meta.pages.length; i++) { scanPage(i); out.push($('#scanmsg').textContent); }
  return out;
});
scan.forEach(s => console.log('scan:', s));

// the depressed compartment must be the answer: that is what the view claims
const agree = await page.evaluate(() => {
  let ok = 0;
  for (let n = 0; n < 200; n++) { const L = preview(); ok += L.drive.indexOf(Math.min(...L.drive)) === L.guess; }
  return ok / 200;
});
if (agree < 0.995) throw new Error('the page says the quietest compartment is the answer, but it was only in ' + agree);
console.log('the quietest compartment is the answer in', (agree * 100).toFixed(1) + '% of trials');

// sound: it starts, notes follow the cells that fired, and it stops
await page.click('#bSound');
await page.waitForFunction(() => sound.played.notes > 50, null, { timeout: 15000 });
console.log('sound:', JSON.stringify(await page.evaluate(() => ({ state: sound.ctx.state, ...sound.played }))));
// a wrong prediction must be heard as dopamine; a test must not
const bass = await page.evaluate(async () => {
  const upTo = async L => { showTrial(L); const b = sound.played.bass; while (last === L && desk.cue < 3) await new Promise(requestAnimationFrame); return sound.played.bass - b; };
  BR.reset(); const learning = await upTo(oneTrial(true)), testing = await upTo(preview());
  return { learning, testing };
});
if (bass.learning !== 1 || bass.testing !== 0) throw new Error('dopamine sound: ' + JSON.stringify(bass));
console.log('dopamine is heard when learning, silent when testing');
await page.click('#bSound');

await page.evaluate(() => { redrawAll(); window.scrollTo(0, 0); });
await page.waitForTimeout(400);
await page.screenshot({ path: `${outdir}/page-top.png`, clip: { x: 0, y: 0, width: 1280, height: 1000 } });
await page.evaluate(() => $('#scan').scrollIntoView());
await page.waitForTimeout(300);
await page.screenshot({ path: `${outdir}/page-scan.png` });
await page.setViewportSize({ width: 400, height: 900 });
await page.evaluate(() => window.scrollTo(0, 0));
await page.waitForTimeout(400);
await page.screenshot({ path: `${outdir}/page-narrow.png` });
const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

if (errors.length) { console.log('CONSOLE ERRORS:'); errors.forEach(e => console.log('  ' + e)); }
console.log('horizontal overflow at 400px:', overflow, 'px');
await browser.close();
if (errors.length) process.exit(1);
if (overflow > 1) process.exit(1);
console.log('OK');
