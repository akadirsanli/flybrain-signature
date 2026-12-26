"""Find candidate ink marks on a scanned page.

This is plain image processing, not learning: binarise, glue neighbouring ink
together, keep the blobs that could be a handwritten mark or a line of print.
The brain never sees a page, only the crops this returns, so the same code runs
in the browser (src/proposals.js) before every classification.
"""
import numpy as np
from scipy import ndimage

MARGIN = 0.14          # of the blob size, added on every side
OUT_W, OUT_H = 96, 32  # the crop the brain is given


def binarise(page):
    """uint8 page -> bool ink mask, threshold relative to the page's own paper."""
    v = page.astype(np.float32)
    paper = np.percentile(v, 85)
    return v < paper - 0.22 * max(paper, 1)


def boxes(page, min_w=0.012, max_w=0.9, min_h=0.004, max_h=0.35):
    """Candidate boxes as (x, y, w, h) in pixels, largest first."""
    H, W = page.shape
    b = binarise(page)
    g = max(2, int(round(W * 0.012)))                    # glue gap: ~1 character
    d = ndimage.binary_dilation(b, np.ones((max(2, g // 3), g)))
    lab, n = ndimage.label(d, np.ones((3, 3)))
    out = []
    for y, x in ndimage.find_objects(lab):
        w, h = x.stop - x.start, y.stop - y.start
        if not (min_w * W <= w <= max_w * W and min_h * H <= h <= max_h * H):
            continue
        sub = b[y, x]
        if sub.mean() < 0.02:
            continue
        out.append((x.start, y.start, w, h))
    out.sort(key=lambda r: -r[2] * r[3])
    return out


def crop(page, box):
    """Letterbox a box into OUT_H x OUT_W, keeping its aspect ratio."""
    x, y, w, h = (int(round(v)) for v in box)
    mx, my = int(w * MARGIN) + 2, int(h * MARGIN) + 2
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(page.shape[1], x + w + mx), min(page.shape[0], y + h + my)
    sub = page[y0:y1, x0:x1]
    if sub.size == 0:
        return np.full((OUT_H, OUT_W), 255, np.uint8)
    sh, sw = sub.shape
    s = min(OUT_W / sw, OUT_H / sh)
    tw, th = max(1, int(round(sw * s))), max(1, int(round(sh * s)))
    yi = (np.arange(th) + 0.5) * sh / th
    xi = (np.arange(tw) + 0.5) * sw / tw
    small = sub[yi.astype(int)][:, xi.astype(int)]
    out = np.full((OUT_H, OUT_W), 255, np.uint8)
    oy, ox = (OUT_H - th) // 2, (OUT_W - tw) // 2
    out[oy:oy + th, ox:ox + tw] = small
    return out


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)
