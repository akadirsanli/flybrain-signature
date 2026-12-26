// Open the built page in a real browser, train the fly, check it learns.
// Run: node test/test_page.mjs [path/to/flybrain.html] [outdir]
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
const page_path = process.argv[2] || path.join(here, '..', 'flybrain.html');
const outdir = process.argv[3] || '/tmp';

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 1000 }, deviceScaleFactor: 2 });
const errors = [];
page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
page.on('pageerror', e => errors.push('pageerror: ' + e.message));

const t0 = Date.now();
await page.goto('file://' + path.resolve(page_path));
await page.waitForSelector('#load', { state: 'detached', timeout: 120000 });
console.log(`loaded and ready in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

const before = await page.evaluate(() => ({ bal: lastEval.bal, trials: BR.trials, nK: BR.nK, nM: BR.nM }));
console.log('untrained:', JSON.stringify(before));
if (Math.abs(before.bal - 0.2) > 0.02) throw new Error('an untrained brain should sit at chance');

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

await page.evaluate(() => { redrawAll(); window.scrollTo(0, 0); });
await page.waitForTimeout(400);
await page.screenshot({ path: `${outdir}/page-top.png`, clip: { x: 0, y: 0, width: 1280, height: 1000 } });
await page.evaluate(() => $('#scan').scrollIntoView());
await page.waitForTimeout(300);
await page.screenshot({ path: `${outdir}/page-scan.png` });
await page.evaluate(() => $('#anat').scrollIntoView());
await page.waitForTimeout(300);
await page.screenshot({ path: `${outdir}/page-anat.png` });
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
