"""Decode the SignverOD parquet files into grayscale page rasters + pages.json.

Usage: python3 tools/prepare_pages.py <raw_dir>

Writes <raw_dir>/pages/<i>.raw (8-bit, 1200 px wide) and <raw_dir>/pages.json
with each page's size and its annotation boxes, scaled to the raster.
"""
import io
import json
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
WIDTH = 1200


def one(arg):
    raw, i, data, obj, image_id = arg
    im = Image.open(io.BytesIO(data))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        im = bg
    im = im.convert("L")
    w, h = im.size
    H = round(h * WIDTH / w)
    im = im.resize((WIDTH, H), Image.BOX if w > WIDTH else Image.BILINEAR)
    open(f"{raw}/pages/{i}.raw", "wb").write(im.tobytes())
    s = WIDTH / w
    return dict(i=i, id=image_id, w=WIDTH, h=H, ow=w, oh=h,
                boxes=[[c] + [round(v * s, 1) for v in bb]
                       for c, bb in zip(obj["category"], obj["bbox"])])


def main(raw):
    import os
    os.makedirs(f"{raw}/pages", exist_ok=True)

    def gen():
        i = 0
        for f in ("so/0.parquet", "so/1.parquet"):
            for batch in pq.ParquetFile(f"{raw}/{f}").iter_batches(32):
                for r in batch.to_pylist():
                    yield raw, i, r["image"]["bytes"], r["objects"], r["image_id"]
                    i += 1

    with Pool(4) as p:
        meta = list(p.imap(one, gen(), 4))
    json.dump(meta, open(f"{raw}/pages.json", "w"))
    print(f"{len(meta)} pages, {sum(len(m['boxes']) for m in meta)} annotated boxes")


if __name__ == "__main__":
    main(sys.argv[1])
