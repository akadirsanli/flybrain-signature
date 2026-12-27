"""Pack everything the browser needs into a few small files.

Usage: python3 tools/export_assets.py <raw_dir> <ds_dir> <out_dir>

Writes:
  connectome.bin  one mushroom body: PN->KC claws, KC->MBON synapses, APL
  crops.png       1-bit sprite sheet of real marks cut from the documents
  crops.json      the label and source page of every crop in the sprite
  pages.png       a few whole documents, for the page scan

The 3-D skeletons are packed separately, by tools/export_brain3d.py.
"""
import json
import os
import struct
import sys

import numpy as np
from PIL import Image

CLASSES = ["signature", "initials", "date", "redaction", "print"]
SIDE = "right"
N_TRAIN, N_TEST = 260, 170      # crops per class
CROP_W, CROP_H, SPRITE_COLS = 96, 32, 40


def pack_connectome(conn, out):
    h = next(x for x in conn["halves"] if x["side"] == SIDE)
    nK, nM = len(h["kc"]), len(h["mbon"])
    pk_k, pk_g, pk_v = h["pk"]
    km_k, km_m, km_s = h["km"]
    buf = bytearray()
    buf += struct.pack("<4sHHHII", b"FLYB", len(conn["glomeruli"]), nK, nM, len(pk_k), len(km_k))
    for k, g, v in zip(pk_k, pk_g, pk_v):
        buf += struct.pack("<HBh", k, g, max(-32768, min(32767, int(v))))
    for k, m, s in zip(km_k, km_m, km_s):
        buf += struct.pack("<HBH", k, m, min(65535, int(s)))
    for v in h["k2a"]:
        buf += struct.pack("<H", min(65535, int(v)))
    for v in h["a2k"]:
        buf += struct.pack("<H", min(65535, int(v)))
    open(f"{out}/connectome.bin", "wb").write(buf)
    meta = dict(glomeruli=conn["glomeruli"], side=SIDE, nK=nK, nM=nM,
                nPK=len(pk_k), nKM=len(km_k), synapses=int(sum(km_s)),
                nPN=conn["nPN"], nPAM=conn["nPAM"], nPPL1=conn["nPPL1"],
                kcType=h["kcType"], mbon=h["mbon"], source=conn["source"])
    json.dump(meta, open(f"{out}/connectome.json", "w"))
    print(f"connectome.bin {len(buf)//1024} KB  KC {nK} MBON {nM} "
          f"claws {len(pk_k)} KC->MBON {len(km_k)}")


def pack_crops(ds, out):
    d = np.load(f"{ds}/feat.npz")
    X, y, src, box = d["X"], d["y"], d["src"], d["box"]
    pages = np.unique(src)
    rng = np.random.default_rng(0)
    rng.shuffle(pages)
    test_pages = set(pages[:int(0.3 * len(pages))].tolist())
    is_test = np.isin(src, list(test_pages))
    keep, split = [], []
    for c in range(len(CLASSES)):
        for want, mask, tag in ((N_TRAIN, ~is_test, 0), (N_TEST, is_test, 1)):
            idx = np.flatnonzero((y == c) & mask)
            take = rng.choice(idx, min(want, len(idx)), replace=False)
            keep += take.tolist()
            split += [tag] * len(take)
    keep, split = np.array(keep), np.array(split)
    n = len(keep)
    rows = (n + SPRITE_COLS - 1) // SPRITE_COLS
    sheet = np.full((rows * CROP_H, SPRITE_COLS * CROP_W), 255, np.uint8)
    for i, k in enumerate(keep):
        r, c = divmod(i, SPRITE_COLS)
        sheet[r * CROP_H:(r + 1) * CROP_H, c * CROP_W:(c + 1) * CROP_W] = np.where(X[k] < 160, 0, 255)
    Image.fromarray(sheet).convert("1").save(f"{out}/crops.png", optimize=True)
    json.dump(dict(classes=CLASSES, cols=SPRITE_COLS, w=CROP_W, h=CROP_H,
                   label=y[keep].tolist(), split=split.tolist(), page=src[keep].tolist(),
                   box=box[keep].round(1).tolist()),
              open(f"{out}/crops.json", "w"))
    print(f"crops.png {os.path.getsize(out + '/crops.png')//1024} KB  {n} crops "
          f"(train {int((split==0).sum())}, held-out {int((split==1).sum())})")


def pack_pages(raw, ds, out, want=4):
    meta = json.load(open(f"{raw}/pages.json"))
    d = np.load(f"{ds}/feat.npz")
    pages = np.unique(d["src"])
    rng = np.random.default_rng(0)
    rng.shuffle(pages)
    test_pages = pages[:int(0.3 * len(pages))]
    by_i = {p["i"]: p for p in meta}
    chosen = []
    for i in test_pages:                       # held-out pages that have a signature
        p = by_i[int(i)]
        kinds = {b[0] for b in p["boxes"]}
        if 1 in kinds and p["w"] >= 1000 and len(p["boxes"]) >= 2:
            chosen.append(p)
        if len(chosen) == want:
            break
    H = max(p["h"] for p in chosen)
    sheet = np.full((H, 1200 * len(chosen)), 255, np.uint8)
    info = []
    for k, p in enumerate(chosen):
        img = np.frombuffer(open(f"{raw}/pages/{p['i']}.raw", "rb").read(), np.uint8).reshape(p["h"], p["w"])
        sheet[:p["h"], k * 1200:k * 1200 + p["w"]] = np.where(img < 160, 0, 255)
        info.append(dict(i=int(p["i"]), x=k * 1200, w=p["w"], h=p["h"],
                         boxes=[[int(b[0])] + [round(v, 1) for v in b[1:]] for b in p["boxes"]]))
    Image.fromarray(sheet).convert("1").save(f"{out}/pages.png", optimize=True)
    json.dump(dict(pages=info, labels={1: "signature", 2: "initials", 3: "redaction", 4: "date"}),
              open(f"{out}/pages.json", "w"))
    print(f"pages.png {os.path.getsize(out + '/pages.png')//1024} KB  {len(chosen)} documents")


if __name__ == "__main__":
    raw, ds, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    conn = json.load(open(f"{ds}/connectome.json"))
    pack_connectome(conn, out)
    pack_crops(ds, out)
    pack_pages(raw, ds, out)
