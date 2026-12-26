"""Pack everything the browser needs into a few small files.

Usage: python3 tools/export_assets.py <raw_dir> <ds_dir> <out_dir>

Writes:
  connectome.bin  one mushroom body: PN->KC claws, KC->MBON synapses, APL
  crops.png       1-bit sprite sheet of real marks cut from the documents
  crops.json      the label and source page of every crop in the sprite
  pages.png       a few whole documents, for the page scan
  skeleton.json   real neuron skeletons, projected to 2-D, for the drawing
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


def neuron_points(raw, conn, lo, sc):
    """Where every neuron of the circuit sits, in the skeleton's own 2-D frame.

    The annotation table gives one point on each neuron in voxels; times
    (4, 4, 40) that is nanometres, the same units as the skeletons, and it lands
    within about 100 nm of a skeleton node. So these are real positions, not a
    layout: the dots in the page are where the cells actually are.
    """
    import pandas as pd
    ann = pd.read_csv(f"{raw}/Supplemental_file1_neuron_annotations.tsv", sep="\t",
                      low_memory=False, usecols=["root_id", "pos_x", "pos_y", "pos_z",
                                                 "cell_class", "side"])
    ann["root_id"] = ann.root_id.astype(str)
    xyz = ann.set_index("root_id")[["pos_x", "pos_y", "pos_z"]]
    h = next(x for x in conn["halves"] if x["side"] == SIDE)

    def project(ids):
        v = xyz.reindex(ids).values.astype(float) * np.array([4.0, 4.0, 40.0])
        out, miss = [], 0
        for p in v:
            if np.isnan(p[0]):
                out.append(None)
                miss += 1
            else:
                out.append([round((p[0] - lo[0]) * sc), round((p[2] - lo[2]) * sc)])
        return out, miss

    kc, miss_kc = project(h["kc"])
    mbon, miss_m = project([m["id"] for m in h["mbon"]])
    side = ann[(ann.side == SIDE) & (ann.cell_class.isin(["DAN", "MBON"]))]
    dan, _ = project(list(side[side.cell_class == "DAN"].root_id))
    if miss_kc or miss_m:
        print(f"  (no position for {miss_kc} KCs and {miss_m} MBONs)")
    return dict(kc=kc, mbon=mbon, dan=[d for d in dan if d])


def pack_skeletons(raw, out, conn, step=10, keep=60, min_len=4, min_step=9.0):
    """Real neuron skeletons -> simplified 2-D polylines, for the anatomical drawing."""
    sel = json.load(open(f"{raw}/sksel.json"))
    want, seen = {"KC": 26, "MBON": 10, "PN": 10, "DAN": 4, "APL": 1}, {}
    picked = []
    for rid, tag in sel:                               # a few of each cell type
        kind = tag.split(":")[0]
        if kind not in want or seen.get(kind, 0) >= want[kind]:
            continue
        seen[kind] = seen.get(kind, 0) + 1
        picked.append((rid, tag))
        if len(picked) >= keep:
            break
    cells = []
    for rid, tag in picked:
        path = f"{raw}/sk/{rid}.swc"
        if not os.path.exists(path) or os.path.getsize(path) < 500:
            continue
        pos, par = {}, {}
        for line in open(path):
            if line.startswith("#"):
                continue
            f = line.split()
            if len(f) >= 7:
                pos[int(f[0])] = (float(f[2]), float(f[3]), float(f[4]))
                par[int(f[0])] = int(f[6])
        kids = {}
        for n, p in par.items():
            kids.setdefault(p, []).append(n)
        lines = []
        for root in [n for n, p in par.items() if p not in pos]:
            stack = [(root, [pos[root]])]
            while stack:
                n, acc = stack.pop()
                ks = kids.get(n, [])
                if not ks:
                    lines.append(acc)
                    continue
                for j, k in enumerate(ks):
                    stack.append((k, acc + [pos[k]] if j == 0 else [pos[n], pos[k]]))
        out_lines = []
        for seg in lines:
            s = seg[::step] + ([seg[-1]] if len(seg) > 1 else [])
            if len(s) > 1:
                out_lines.append(s)
        if out_lines:
            cells.append(dict(id=rid, tag=tag, lines=out_lines))
    pts = np.array([p for c in cells for l in c["lines"] for p in l])
    lo, hi = pts.min(0), pts.max(0)
    sc = 1000.0 / (hi - lo).max()

    def simplify(line):
        """Project to 2-D and drop points closer together than min_step."""
        out, last = [], None
        for p in line:
            q = (round((p[0] - lo[0]) * sc), round((p[2] - lo[2]) * sc))
            if last is None or abs(q[0] - last[0]) + abs(q[1] - last[1]) >= min_step:
                out.append(list(q))
                last = q
        if len(out) > 1 and out[-1] != list(q):
            out.append(list(q))
        return out

    res = []
    for c in cells:
        lines = [s for s in (simplify(l) for l in c["lines"]) if len(s) >= min_len]
        if lines:
            res.append(dict(tag=c["tag"], lines=lines))
    doc = dict(cells=res, size=[round((hi[0] - lo[0]) * sc), round((hi[2] - lo[2]) * sc)])
    doc.update(neuron_points(raw, conn, lo, sc))
    json.dump(doc, open(f"{out}/skeleton.json", "w"))
    print(f"skeleton.json {os.path.getsize(out + '/skeleton.json')//1024} KB  "
          f"{len(res)} drawn neurons, {sum(len(l) for c in res for l in c['lines'])} points, "
          f"{len(doc['kc'])} KC + {len(doc['mbon'])} MBON + {len(doc['dan'])} DAN positions")


if __name__ == "__main__":
    raw, ds, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    conn = json.load(open(f"{ds}/connectome.json"))
    pack_connectome(conn, out)
    pack_crops(ds, out)
    pack_pages(raw, ds, out)
    pack_skeletons(raw, out, conn)
