"""Every neuron of the circuit as a simplified 3-D skeleton, for src/brain3d.js.

Usage: python3 tools/export_brain3d.py <raw_dir> <connectome.json> <out_dir>

Fetches the public FlyWire skeleton of each neuron, prunes short twigs, thins
the points, and packs them. Shapes are simplified, never invented: every point
written out is a node of the traced skeleton. Full files are not kept; the
simplified ones are cached in <raw_dir>/sk3d so a rerun is quick.

brain3d.bin   little endian: "FB3D", u32 neurons, u32 lines, u32 points, then
              u8 kind[neurons], u16 index[neurons], u16 soma[neurons*3],
              u16 lineNeuron[lines], u16 lineLen[lines],
              then for x, y and z the low bytes followed by the high bytes of
              the zigzag deltas along each line (planes, so that gzip bites),
              u8 path[points]  distance from where the signal enters the cell
brain3d.json  neuron kinds, frame, landmarks, and the DAN->MBON synapse counts
"""
import json
import os
import pickle
import re
import struct
import sys
import urllib.request
from collections import Counter, defaultdict
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd

URL = "https://storage.googleapis.com/flywire-data/codex/skeletons/fafb/lod1/{}.swc"
KINDS = ["PN", "KC", "MBON", "DAN", "APL"]
#        shortest twig kept (nm), spacing between kept points (nm)
DETAIL = {"PN": (22000, 7000), "KC": (11000, 8500), "MBON": (24000, 6500),
          "DAN": (34000, 8500), "APL": (30000, 7000)}
UNIT = 100.0                                    # nm per stored step


def simplify(text, kind):
    """SWC text -> (nodes xyz, parent index) with twigs pruned and points thinned."""
    rows = [l.split() for l in text.splitlines() if l and l[0] != "#"]
    ids = {int(r[0]): i for i, r in enumerate(rows)}
    xyz = np.array([[float(v) for v in r[2:5]] for r in rows])
    par = np.array([ids.get(int(r[6]), -1) for r in rows])
    kids = defaultdict(list)
    for i, p in enumerate(par):
        kids[p].append(i)
    twig, gap = DETAIL[kind]
    roots = kids[-1]
    order, stack = [], list(roots)
    while stack:
        n = stack.pop()
        order.append(n)
        stack += kids[n]
    step = np.where(par >= 0, np.linalg.norm(xyz - xyz[par], axis=1), 0)
    reach = np.zeros(len(rows))                 # longest way down from each node
    for n in reversed(order):
        if par[n] >= 0:
            reach[par[n]] = max(reach[par[n]], reach[n] + step[n])
    # the biggest traced piece only: stray fragments are not joined up by hand
    main = max(roots, key=lambda r: reach[r])
    out, up = [], []
    stack = [(main, -1)]
    while stack:                                # walk each branch, longest child first
        n, last = stack.pop()
        out.append(xyz[n]); up.append(last)
        here, run = len(out) - 1, 0.0
        while True:
            ch = sorted(kids[n], key=lambda c: -(reach[c] + step[c]))
            for c in ch[1:]:
                if reach[c] + step[c] >= twig:
                    if up[here] is not None and not np.array_equal(out[here], xyz[n]):
                        out.append(xyz[n]); up.append(here); here, run = len(out) - 1, 0.0
                    stack.append((c, here))
            if not ch:
                if run > 0:
                    out.append(xyz[n]); up.append(here)
                break
            n = ch[0]
            run += step[n]
            if run >= gap:
                out.append(xyz[n]); up.append(here); here, run = len(out) - 1, 0.0
    return np.array(out), np.array(up)


def fetch(job):
    rid, kind, cache = job
    path = f"{cache}/{rid}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    for attempt in range(4):
        try:
            text = urllib.request.urlopen(URL.format(rid), timeout=60).read().decode()
            res = simplify(text, kind)
            pickle.dump(res, open(path, "wb"))
            return res
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            pass
    return None


def distances(xyz, up, start):
    """Path length along the skeleton from node `start` to every node."""
    nb = defaultdict(list)
    for i, p in enumerate(up):
        if p >= 0:
            d = float(np.linalg.norm(xyz[i] - xyz[p]))
            nb[i].append((p, d)); nb[p].append((i, d))
    dist = np.full(len(xyz), -1.0)
    dist[start] = 0
    stack = [start]
    while stack:
        n = stack.pop()
        for m, d in nb[n]:
            if dist[m] < 0:
                dist[m] = dist[n] + d
                stack.append(m)
    return np.maximum(dist, 0)


def overlap(a, b, size=6000):
    """Centre of the space two sets of neurons share, weighted by how much."""
    ca = Counter(map(tuple, (np.vstack(a) // size).astype(int)))
    cb = Counter(map(tuple, (np.vstack(b) // size).astype(int)))
    keys = [k for k in ca if k in cb]
    w = np.array([min(ca[k], cb[k]) for k in keys], float) ** 2
    return ((np.array(keys) + 0.5) * size * w[:, None]).sum(0) / w.sum()


def main(raw, conn_path, out):
    conn = json.load(open(conn_path))
    h = next(x for x in conn["halves"] if x["side"] == "right")
    ann = pd.read_csv(f"{raw}/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    ann = ann.drop_duplicates("root_id").set_index("root_id")
    con = pd.read_parquet(f"{raw}/con.parquet")
    kc = [int(i) for i in h["kc"]]
    mb = [int(m["id"]) for m in h["mbon"]]
    gl = {g: i for i, g in enumerate(conn["glomeruli"])}

    is_pn = (ann.cell_class == "ALPN") & (ann.cell_sub_class == "uniglomerular")
    is_dan = (ann.cell_class == "DAN") & ann.cell_type.astype(str).str.match(r"PPL10\d|PAM")
    pn = sorted(set(con[con.pre_root_id.isin(ann.index[is_pn]) & con.post_root_id.isin(kc)].pre_root_id))
    dm = con[con.pre_root_id.isin(ann.index[is_dan]) & con.post_root_id.isin(mb)]
    dm = dm.groupby(["pre_root_id", "post_root_id"]).syn_count.sum()
    dan = sorted({a for a, _ in dm.index})
    jobs = ([(i, "PN", gl[str(ann.cell_type[i]).split("_")[0]]) for i in pn]
            + [(i, "KC", k) for k, i in enumerate(kc)] + [(i, "MBON", k) for k, i in enumerate(mb)]
            + [(i, "DAN", k) for k, i in enumerate(dan)] + [(int(h["apl"]), "APL", 0)])
    cache = f"{raw}/sk3d"
    os.makedirs(cache, exist_ok=True)
    with ThreadPool(24) as p:
        sk = p.map(fetch, [(i, k, cache) for i, k, _ in jobs], 4)
    have = [(j, s) for j, s in zip(jobs, sk) if s is not None and len(s[0]) > 2]
    lost = Counter(j[1] for j, s in zip(jobs, sk) if s is None or len(s[0]) <= 2)
    by = defaultdict(list)
    for (_, kind, _), (xyz, _) in have:
        by[kind].append(xyz)
    calyx, lobes = overlap(by["PN"], by["KC"]), overlap(by["MBON"], by["KC"])

    # where the signal enters each kind of neuron
    enter = {"KC": calyx, "MBON": lobes, "APL": lobes}
    raw_d, top = [], defaultdict(list)
    for (_, kind, _), (xyz, up) in have:
        s = int(np.argmin(np.linalg.norm(xyz - enter[kind], axis=1))) if kind in enter else 0
        d = distances(xyz, up, s)
        raw_d.append(d); top[kind].append(d.max())
    scale = {k: np.percentile(v, 90) for k, v in top.items()}

    lo = np.min([x.min(0) for _, (x, _) in have], axis=0)
    hi = np.max([x.max(0) for _, (x, _) in have], axis=0)
    ln, ll, P, D = [], [], [], []
    for n, (((_, kind, _), (xyz, up)), d) in enumerate(zip(have, raw_d)):
        q = np.round((xyz - lo) / UNIT).astype(np.int64)
        line = []

        def flush():
            if len(line) > 1:
                ln.append(n); ll.append(len(line))
                P.append(np.diff(q[line], axis=0, prepend=np.zeros((1, 3), np.int64)))
                D.append(np.clip(d[line] / scale[kind] * 255, 0, 255))
        for i, p in enumerate(up):
            if p != i - 1 or p < 0:
                flush(); line = [p] if p >= 0 else []
            line.append(i)
        flush()
    P, D = np.vstack(P), np.concatenate(D).round().astype(np.uint8)
    soma = np.array([np.round((x[0] - lo) / UNIT) for _, (x, _) in have]).astype("<u2")
    with open(f"{out}/brain3d.bin", "wb") as f:
        f.write(struct.pack("<4sIII", b"FB3D", len(have), len(ln), len(P)))
        f.write(np.array([KINDS.index(j[1]) for j, _ in have], np.uint8).tobytes())
        f.write(np.array([j[2] for j, _ in have], "<u2").tobytes())
        f.write(soma.tobytes())
        f.write(np.array(ln, "<u2").tobytes()); f.write(np.array(ll, "<u2").tobytes())
        for a in range(3):
            zz = np.where(P[:, a] >= 0, P[:, a] * 2, -P[:, a] * 2 - 1).astype("<u2")
            f.write((zz & 255).astype(np.uint8).tobytes()); f.write((zz >> 8).astype(np.uint8).tobytes())
        f.write(D.tobytes())
    al = np.median([x[0] for (j, (x, _)) in have if j[1] == "PN"], axis=0)
    json.dump(dict(kinds=KINDS, unit=UNIT, size=((hi - lo) / UNIT).tolist(),
                   calyx=((calyx - lo) / UNIT).tolist(), lobes=((lobes - lo) / UNIT).tolist(),
                   pnSoma=((al - lo) / UNIT).tolist(),
                   count={k: len(v) for k, v in by.items()}, missing=dict(lost),
                   dan=[dict(type=str(ann.cell_type[i]),
                             to=[[mb.index(m), int(s)] for m, s in dm[i].items()]) for i in dan]),
              open(f"{out}/brain3d.json", "w"))
    print({k: len(v) for k, v in by.items()}, "missing", dict(lost), f"{len(ln)} lines, {len(P)} points,",
          os.path.getsize(f"{out}/brain3d.bin") // 1024, "KB")


if __name__ == "__main__":
    main(*sys.argv[1:4])
