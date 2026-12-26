"""Build the training set: candidate ink marks cut from the SignverOD pages.

Usage: python3 tools/make_dataset.py <raw_dir> <out_dir>

tools/proposals.py finds the candidate marks on each page; a candidate is
labelled by the annotated box it overlaps most (IoU >= 0.45), and candidates
that overlap nothing become "print". Each crop keeps the page it came from, so
train and test can be split by document, never by crop.

Classes: signature, initials, date, redaction, print.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import proposals as P

CLASSES = ["signature", "initials", "date", "redaction", "print"]
BOX_CLASS = {1: "signature", 2: "initials", 4: "date", 3: "redaction"}
IOU_HIT, IOU_MISS = 0.45, 0.05


def page_items(args):
    raw, p = args
    img = np.frombuffer(open(f"{raw}/pages/{p['i']}.raw", "rb").read(), np.uint8).reshape(p["h"], p["w"])
    truth = [(BOX_CLASS[b[0]], (b[1], b[2], b[3], b[4])) for b in p["boxes"] if b[0] in BOX_CLASS]
    out = []
    for cand in P.boxes(img)[:40]:
        best, lab = 0.0, None
        for name, t in truth:
            v = P.iou(cand, t)
            if v > best:
                best, lab = v, name
        if best >= IOU_HIT:
            pass
        elif best <= IOU_MISS:
            lab = "print"
        else:
            continue
        out.append((P.crop(img, cand), CLASSES.index(lab), p["i"], cand, best))
    # the annotated boxes themselves, so every signature and initial is learnable
    for name, t in truth:
        out.append((P.crop(img, t), CLASSES.index(name), p["i"], t, 1.0))
    return out


def main(raw, out):
    pages = json.load(open(f"{raw}/pages.json"))
    from multiprocessing import Pool
    with Pool(4) as pool:
        res = pool.map(page_items, [(raw, p) for p in pages], 16)
    items = [i for r in res for i in r]
    X = np.stack([i[0] for i in items])
    y = np.array([i[1] for i in items], np.int16)
    src = np.array([i[2] for i in items], np.int32)
    box = np.array([i[3] for i in items], np.float32)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(f"{out}/marks.npz", X=X, y=y, src=src, box=box, classes=CLASSES)
    print("crops", X.shape, {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
          "pages", len(set(src.tolist())))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
