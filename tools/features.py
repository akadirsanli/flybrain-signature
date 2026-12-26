"""The sensory front end: a 96x32 ink window -> 56 fixed channels.

These 56 channels stand in for the 56 glomeruli of the fly's antennal lobe.
Nothing here is learned or fitted: the filters are fixed, identical for every
class, and no label is ever used. All learning in this project happens later,
at the KC->MBON synapses, by the dopamine-gated rule.

src/sensor.js is a port of this file and test/test_sensor.py checks the two
agree to within rounding.
"""
import numpy as np
from scipy import ndimage

N_CHANNELS = 56
H, W = 32, 96
ANG8 = np.arange(8) * np.pi / 8
ANG4 = np.arange(4) * np.pi / 4


def ink(x):
    """uint8 window -> ink in [0,1], contrast-normalised inside the window."""
    v = 1.0 - np.asarray(x, np.float32) / 255.0
    lo = np.percentile(v, 20, axis=(-2, -1), keepdims=True)
    hi = np.percentile(v, 99, axis=(-2, -1), keepdims=True)
    return np.clip((v - lo) / np.maximum(hi - lo, 1e-3), 0, 1)


def _box(v, thr=0.25):
    """Bounding box of the ink, as (r0, r1, c0, c1); the whole window if empty."""
    col, row = v.sum(0), v.sum(1)
    cs = np.flatnonzero(col > thr * col.max() + 1e-9)
    rs = np.flatnonzero(row > thr * row.max() + 1e-9)
    if len(cs) < 2 or len(rs) < 2:
        return 0, H, 0, W
    return rs[0], rs[-1] + 1, cs[0], cs[-1] + 1


def _grid(a, rows, cols):
    """Sum a 2-D map over a rows x cols grid of equal boxes -> rows*cols values."""
    h, w = a.shape
    ri = (np.arange(h) * rows // h)
    ci = (np.arange(w) * cols // w)
    out = np.zeros(rows * cols, np.float32)
    np.add.at(out, (ri[:, None] * cols + ci[None, :]).ravel(), a.ravel())
    return out


def features_one(x):
    v = ink(x)
    r0, r1, c0, c1 = _box(v)
    crop = v[r0:r1, c0:c1]
    f = np.zeros(N_CHANNELS, np.float32)

    gx = np.zeros_like(crop)
    gy = np.zeros_like(crop)
    if crop.shape[1] > 2:
        gx[:, 1:-1] = crop[:, 2:] - crop[:, :-2]
    if crop.shape[0] > 2:
        gy[1:-1, :] = crop[2:, :] - crop[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) % np.pi
    scale = 32.0 / max(crop.size, 1) ** 0.5

    # 0..15  oriented edge energy, 4 orientations x 4 zones of the ink box
    for k, a in enumerate(ANG4):
        f[k * 4:k * 4 + 4] = _grid(np.maximum(np.cos(2 * (ang - a)), 0) * mag, 2, 2) * scale
    # 16..23 ink density, 2 rows x 4 columns of the ink box
    f[16:24] = _grid(crop, 2, 4) * scale
    # 24..31 orientation histogram of the whole ink box
    for k, a in enumerate(ANG8):
        f[24 + k] = (np.maximum(np.cos(2 * (ang - a)), 0) ** 3 * mag).sum() * scale

    b = (v > 0.4)
    e = b.astype(np.float32)
    # 32..35 stroke thickness: ink surviving 1..4 rounds of erosion
    for k in range(4):
        e = np.minimum.reduce([e, np.roll(e, 1, 0), np.roll(e, -1, 0),
                               np.roll(e, 1, 1), np.roll(e, -1, 1)])
        f[32 + k] = e.sum() * 0.1
    # 36..39 local stroke topology: pixels with 1, 2, 3, 4+ inked neighbours
    nb = sum(np.roll(np.roll(b, dy, 0), dx, 1).astype(np.int8)
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
    for k, (lo, hi) in enumerate(((1, 2), (2, 3), (3, 4), (4, 9))):
        f[36 + k] = ((nb >= lo) & (nb < hi) & b).sum() * 0.1

    # 40..43 connected components: how the ink is broken up
    lab, n = ndimage.label(b, np.ones((3, 3)))
    if n:
        sz = np.bincount(lab.ravel())[1:].astype(np.float32)
        f[40] = np.log1p(n) * 4
        f[41] = sz.max() / sz.sum() * 10
        f[42] = np.log1p(sz.mean()) * 3
        f[43] = np.log1p(sz.std()) * 3

    # 44..47 horizontal structure: inked column runs and the gaps between them
    colon = crop.sum(0) > 0.08 * crop.sum(0).max() + 1e-9
    d = np.diff(colon.astype(np.int8))
    starts = np.flatnonzero(d > 0)
    f[44] = len(starts) * 2
    f[45] = colon.mean() * 20
    if len(starts) > 1:
        gaps = np.diff(starts).astype(np.float32)
        f[46] = np.log1p(gaps.mean()) * 4
        f[47] = gaps.std() / (gaps.mean() + 1e-6) * 8      # regular gaps = printed text
    # 48..51 vertical structure: baseline sharpness and row runs
    rp = crop.sum(1)
    f[48] = rp.max() / (rp.mean() + 1e-6) * 2
    f[49] = (rp > 0.3 * rp.max()).mean() * 20
    f[50] = (np.diff((rp > rp.mean()).astype(np.int8)) > 0).sum() * 4
    f[51] = (r1 - r0) / H * 20
    # 52..55 where the ink sits in the window, and how big it is
    f[52] = v.sum() * 0.25
    f[53] = (c1 - c0) / W * 20
    f[54] = (r1 - r0) / max(c1 - c0, 1) * 20
    f[55] = crop.mean() * 20
    return f


def features(x):
    x = np.asarray(x)
    if x.ndim == 2:
        return features_one(x)
    return np.stack([features_one(p) for p in x])


def main(ds):
    """Read <ds>/marks.npz, write <ds>/feat.npz with the 56 channels added."""
    import os
    from multiprocessing import Pool
    d = np.load(f"{ds}/marks.npz")
    X = d["X"]
    with Pool(min(8, os.cpu_count() or 4)) as p:
        F = np.stack(p.map(features_one, list(X), 256))
    np.savez(f"{ds}/feat.npz", F=F.astype(np.float32), y=d["y"], src=d["src"],
             box=d["box"], X=X)
    print(f"{ds}/feat.npz: {F.shape[0]} crops x {F.shape[1]} channels")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
