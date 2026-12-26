"""Add your own labelled documents to the training data.

Usage: python3 tools/import_documents.py <images_dir> <labels.csv> <raw_dir>

<images_dir>  a folder of page images (png, jpg, tif, bmp, webp)
<labels.csv>  one row per annotated mark, with a header:

                  file,class,x,y,w,h
                  invoice_01.png,signature,812,1455,430,120
                  invoice_01.png,date,1180,1460,210,60
                  form_7.jpg,initials,96,300,70,58

              class is one of: signature, initials, date, redaction
              x,y,w,h are pixels in the ORIGINAL image, origin top-left.
              A page listed in <images_dir> with no row in the CSV is still
              imported: every mark on it becomes a "print" example, which is
              useful and cheap. Rows whose box falls outside the image, or
              whose file is missing, are reported and skipped.

<raw_dir>     the same directory tools/prepare_pages.py writes to. New pages
              are appended; existing ones are left alone, so you can run this
              as often as new documents arrive.

Then carry on with the normal pipeline:

    python3 tools/make_dataset.py <raw_dir> ds
    python3 tools/features.py ds
    python3 tools/export_assets.py <raw_dir> ds assets
    python3 tools/build.py assets index.html

Nothing in this script looks at the labels for anything but bookkeeping; no
model is fitted here.
"""
import csv
import json
import os
import sys
from collections import defaultdict

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
WIDTH = 1200                      # pages are stored 1200 px wide, as in prepare_pages.py
EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
# the integer codes tools/make_dataset.py expects
CLASS_CODE = {"signature": 1, "initials": 2, "redaction": 3, "date": 4}


def flatten(im):
    """Any input image -> 8-bit grayscale on a white background."""
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        im = bg
    return im.convert("L")


def main(images, labels_csv, raw):
    rows = defaultdict(list)
    bad = []
    with open(labels_csv, newline="", encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            need = ("file", "class", "x", "y", "w", "h")
            if any(r.get(k) in (None, "") for k in need):
                bad.append(f"line {n}: needs columns {', '.join(need)}")
                continue
            cls = r["class"].strip().lower()
            if cls not in CLASS_CODE:
                bad.append(f"line {n}: unknown class {r['class']!r}; "
                           f"use one of {', '.join(CLASS_CODE)}")
                continue
            try:
                box = [float(r[k]) for k in ("x", "y", "w", "h")]
            except ValueError:
                bad.append(f"line {n}: x,y,w,h must be numbers")
                continue
            if box[2] <= 0 or box[3] <= 0:
                bad.append(f"line {n}: width and height must be positive")
                continue
            rows[os.path.basename(r["file"].strip())].append((cls, box))

    files = sorted(f for f in os.listdir(images)
                   if os.path.splitext(f)[1].lower() in EXT)
    if not files:
        sys.exit(f"no images in {images}")
    for f in rows:
        if f not in files:
            bad.append(f"{f}: listed in the CSV but not in {images}")

    os.makedirs(f"{raw}/pages", exist_ok=True)
    meta_path = f"{raw}/pages.json"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
    have = {m.get("id") for m in meta}
    nxt = max((m["i"] for m in meta), default=-1) + 1

    added, per_class = 0, defaultdict(int)
    for fn in files:
        page_id = f"import:{fn}"
        if page_id in have:
            continue
        im = flatten(Image.open(os.path.join(images, fn)))
        w, h = im.size
        H = round(h * WIDTH / w)
        im = im.resize((WIDTH, H), Image.BOX if w > WIDTH else Image.BILINEAR)
        open(f"{raw}/pages/{nxt}.raw", "wb").write(im.tobytes())
        s = WIDTH / w
        boxes = []
        for cls, (x, y, bw, bh) in rows.get(fn, []):
            if x < 0 or y < 0 or x + bw > w or y + bh > h:
                bad.append(f"{fn}: box {x},{y},{bw},{bh} falls outside the "
                           f"{w}x{h} image")
                continue
            boxes.append([CLASS_CODE[cls]] + [round(v * s, 1) for v in (x, y, bw, bh)])
            per_class[cls] += 1
        meta.append(dict(i=nxt, id=page_id, w=WIDTH, h=H, ow=w, oh=h, boxes=boxes))
        nxt += 1
        added += 1

    json.dump(meta, open(meta_path, "w"))
    counts = ", ".join(f"{k} {v}" for k, v in sorted(per_class.items())) or "none"
    print(f"added {added} pages ({len(meta)} in {meta_path} now), "
          f"{sum(per_class.values())} boxes: {counts}")
    if bad:
        print(f"\n{len(bad)} row(s) skipped:")
        for b in bad[:40]:
            print("  " + b)
        if len(bad) > 40:
            print(f"  ... and {len(bad) - 40} more")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
