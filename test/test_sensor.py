"""Check that src/sensor.js computes the same 56 channels as tools/features.py.

Run: python3 test/test_sensor.py <feat.npz>   (needs node)
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/tools")
from features import features  # noqa: E402

RUNNER = """
import {features} from '%s/src/sensor.js';
import {readFileSync} from 'fs';
const data = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const out = data.map(px => Array.from(features(Uint8Array.from(px))).map(v => +v.toFixed(4)));
console.log(JSON.stringify(out));
""" % ROOT


def main(path):
    d = np.load(path, allow_pickle=True)
    X = d["X"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), 40, replace=False)
    crops = X[idx]
    tmp = "/tmp/_sensor_in.json"
    json.dump([c.ravel().tolist() for c in crops], open(tmp, "w"))
    open("/tmp/_sensor.mjs", "w").write(RUNNER)
    js = np.array(json.loads(subprocess.run(
        ["node", "/tmp/_sensor.mjs", tmp], capture_output=True, text=True, check=True).stdout))
    py = features(crops)
    err = np.abs(js - py)
    rel = err / np.maximum(np.abs(py), 1e-3)
    # float32 in the browser against float64 here, so allow rounding, nothing more
    bad = np.argwhere((err > 5e-3) & (rel > 1e-2))
    print(f"{len(crops)} crops   max abs {err.max():.5f}   max rel {rel.max():.5f}")
    assert not len(bad), (f"sensor.js and features.py disagree on {len(bad)} values, "
                          f"channels {sorted(set(bad[:, 1].tolist()))}")
    print("OK: the browser front end matches the reference on all 56 channels")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "ds", "feat.npz"))
