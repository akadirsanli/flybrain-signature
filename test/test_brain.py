"""Check that src/brain.js is the same brain as tools/brain.py.

Compares, on the same inputs: the Kenyon-cell code, the compartment drives, and
the weights after a run of conditioning trials.

Run: python3 test/test_brain.py <assets_dir> <feat.npz>   (needs node)
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/tools")
import brain as B  # noqa: E402

RUNNER = """
import {readFileSync} from 'fs';
import {Brain, parseConnectome} from '%s/src/brain.js';
const [binPath, metaPath, inPath] = process.argv.slice(2);
const buf = readFileSync(binPath);
const conn = parseConnectome(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
const job = JSON.parse(readFileSync(inPath, 'utf8'));
const br = new Brain(conn, meta, job.nClasses, {sparsity: job.sparsity, wMax: job.wMax});
br.setGain(job.gain);
const codes = [], drives = [];
for (const x of job.X) {
  br.code(Float32Array.from(x));
  codes.push(Array.from(br.kcRate).map(v => +v.toFixed(5)));
  drives.push(Array.from(br.drive()).map(v => +v.toFixed(6)));
}
for (const [i, label, eta] of job.trials) { br.code(Float32Array.from(job.X[i])); br.learn(label, eta); }
const after = [];
for (const x of job.X) { br.code(Float32Array.from(x)); after.push(Array.from(br.evidence()).map(v => +v.toFixed(5))); }
console.log(JSON.stringify({codes, drives, after, group: Array.from(br.group), w: br.w.length,
                            wsum: +Array.from(br.w).reduce((a, c) => a + c, 0).toFixed(3)}));
""" % ROOT


def main(assets, feats):
    d = np.load(feats)
    F = d["F"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(F), 12, replace=False)
    X = F[idx]
    gain = (1.0 / np.maximum(np.percentile(F, 75, axis=0), 1e-3) * 12)

    meta = json.load(open(f"{assets}/connectome.json"))
    full = json.load(open(f"{os.path.dirname(assets)}/ds/connectome.json"))
    half = dict(full, halves=[h for h in full["halves"] if h["side"] == meta["side"]])

    B.W_MAX, B.SPARSITY = 2.5, 0.03
    py = B.Brain(half, n_classes=5, gain=gain)
    trials = [[int(i), int(i % 5), 0.3] for i in range(len(X))] * 3

    job = dict(X=[x.tolist() for x in X], gain=gain.tolist(), nClasses=5,
               sparsity=B.SPARSITY, wMax=B.W_MAX, trials=trials)
    json.dump(job, open("/tmp/_brain_in.json", "w"))
    open("/tmp/_brain.mjs", "w").write(RUNNER)
    out = subprocess.run(["node", "/tmp/_brain.mjs", f"{assets}/connectome.bin",
                          f"{assets}/connectome.json", "/tmp/_brain_in.json"],
                         capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)

    assert list(js["group"]) == list(py.group), "compartment groups differ"
    codes = np.array(js["codes"])
    pyc = py.code(X)
    e1 = np.abs(codes - pyc).max()
    drives = np.array(js["drives"])
    e2 = np.abs(drives - py.drive(pyc)).max()
    print(f"KC code: max abs diff {e1:.6f}   sparsity js {(codes>0).mean():.4f} "
          f"py {(pyc>0).mean():.4f}")
    print(f"compartment drive before learning: max abs diff {e2:.6f}")

    for i, label, eta in trials:
        py.learn(py.code(X[i]), label, eta)
    pe = np.stack([py.evidence(py.code(x)) for x in X])
    e3 = np.abs(np.array(js["after"]) - pe).max()
    print(f"evidence after {len(trials)} conditioning trials: max abs diff {e3:.6f}")
    assert e1 < 2e-3 and e2 < 2e-3 and e3 < 5e-3, "brain.js and brain.py disagree"
    print("OK: the browser brain matches the reference brain")


if __name__ == "__main__":
    
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "assets"),
         sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "ds", "feat.npz"))
