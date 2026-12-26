"""Write the whole crop set as a flat binary, for tools/benchmark.mjs.

Usage: python3 tools/export_bench.py <ds_dir> <out.bin>

Layout: uint32 n, uint32 nChannels, then n*(nChannels float32), n uint8 labels,
n uint8 split (0 train, 1 held out), n uint32 page ids.
"""
import struct
import sys

import numpy as np

ds, out = sys.argv[1], sys.argv[2]
d = np.load(f"{ds}/feat.npz")
F, y, src = d["F"].astype(np.float32), d["y"].astype(np.uint8), d["src"]
pages = np.unique(src)
rng = np.random.default_rng(0)
rng.shuffle(pages)
split = np.isin(src, pages[:int(0.3 * len(pages))]).astype(np.uint8)
with open(out, "wb") as f:
    f.write(struct.pack("<II", len(y), F.shape[1]))
    f.write(F.tobytes())
    f.write(y.tobytes())
    f.write(split.tobytes())
    f.write(src.astype(np.uint32).tobytes())
print(f"{out}: {len(y)} crops, {F.shape[1]} channels, "
      f"{int((split==0).sum())} train / {int(split.sum())} held out, "
      f"{len(pages)} documents")
