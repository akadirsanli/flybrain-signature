"""Round-trip test for tools/import_documents.py.

Draws two synthetic pages, imports them with a labels CSV, then runs the real
tools/make_dataset.py over the result and checks the marks come back with the
labels they were given.

Run: python3 test/test_import.py
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def draw_pages(d):
    """Two pages: lines of 'print', one blob per annotated class."""
    boxes = []
    for p, marks in enumerate([[("signature", 300, 1500, 520, 150),
                                ("date", 1000, 1520, 260, 70)],
                               [("initials", 160, 400, 110, 90),
                                ("redaction", 700, 900, 400, 60)]]):
        im = Image.new("L", (1700, 2200), 255)
        g = ImageDraw.Draw(im)
        for row in range(14):                       # body text
            y = 120 + row * 70
            x = 150
            while x < 1500:
                wd = 40 + (row * 7 + x) % 70
                g.rectangle([x, y, x + wd, y + 26], fill=0)
                x += wd + 22
        for cls, x, y, w, h in marks:
            if cls == "redaction":
                g.rectangle([x, y, x + w, y + h], fill=0)
            elif cls == "signature":                # one long wavy stroke
                pts = [(x + i, y + h // 2 + int(h * 0.42 * np.sin(i / 26.0)))
                       for i in range(w)]
                g.line(pts, fill=0, width=5)
            else:                                   # a few short strokes
                for k in range(3):
                    g.line([(x + k * w // 3 + 6, y + h), (x + k * w // 3 + w // 5, y)],
                           fill=0, width=4)
            boxes.append((f"page{p}.png", cls, x, y, w, h))
        im.save(f"{d}/img/page{p}.png")
    return boxes


def main():
    d = tempfile.mkdtemp(prefix="flybrain-import-")
    try:
        os.makedirs(f"{d}/img")
        os.makedirs(f"{d}/raw")
        boxes = draw_pages(d)
        with open(f"{d}/labels.csv", "w", newline="") as f:
            wtr = csv.writer(f)
            wtr.writerow(["file", "class", "x", "y", "w", "h"])
            wtr.writerows(boxes)
            wtr.writerow(["page0.png", "signature", 9000, 9000, 50, 50])  # outside
            wtr.writerow(["ghost.png", "date", 10, 10, 50, 50])           # missing

        r = subprocess.run([sys.executable, f"{ROOT}/tools/import_documents.py",
                            f"{d}/img", f"{d}/labels.csv", f"{d}/raw"],
                           capture_output=True, text=True)
        print(r.stdout.strip())
        assert r.returncode == 0, r.stderr
        assert "2 row(s) skipped" in r.stdout, "the two bad rows should be reported"

        meta = json.load(open(f"{d}/raw/pages.json"))
        assert len(meta) == 2, meta
        for m in meta:
            size = os.path.getsize(f"{d}/raw/pages/{m['i']}.raw")
            assert size == m["w"] * m["h"], (size, m["w"], m["h"])
            assert m["w"] == 1200 and m["ow"] == 1700
        assert sum(len(m["boxes"]) for m in meta) == 4

        # importing again must not duplicate the pages
        subprocess.run([sys.executable, f"{ROOT}/tools/import_documents.py",
                        f"{d}/img", f"{d}/labels.csv", f"{d}/raw"],
                       capture_output=True, text=True, check=True)
        assert len(json.load(open(f"{d}/raw/pages.json"))) == 2, "import is not idempotent"

        r = subprocess.run([sys.executable, f"{ROOT}/tools/make_dataset.py",
                            f"{d}/raw", f"{d}/ds"], capture_output=True, text=True)
        print(r.stdout.strip())
        assert r.returncode == 0, r.stderr
        z = np.load(f"{d}/ds/marks.npz")
        classes = list(z["classes"])
        got = {c: int((z["y"] == i).sum()) for i, c in enumerate(classes)}
        for c in ("signature", "initials", "date", "redaction"):
            assert got[c] >= 1, f"{c} did not survive the pipeline: {got}"
        assert got["print"] >= 10, f"too few print examples: {got}"
        assert z["X"].shape[1:] == (32, 96), z["X"].shape
        print("crops per class:", got)
        print("OK: documents imported and read back by the normal pipeline")
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
