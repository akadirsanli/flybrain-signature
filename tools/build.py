"""Build the single-file page: src/*.js + the assets, inlined into one HTML file.

Usage: python3 tools/build.py <assets_dir> <out.html>   (out.html is index.html)
"""
import base64
import gzip
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = ["sensor.js", "brain.js", "proposals.js", "desk.js", "brain3d.js", "sound.js", "app.js"]
ASSETS = [("connectome", "connectome.bin", True), ("meta", "connectome.json", True),
          ("crops", "crops.png", False), ("cropMeta", "crops.json", True),
          ("pages", "pages.png", False), ("pageMeta", "pages.json", False),
          ("brain3d", "brain3d.bin", True), ("brain3dMeta", "brain3d.json", True)]


def strip_modules(src):
    """ESM for the tests, one plain script for the page."""
    src = re.sub(r"^import .*?;\s*$", "", src, flags=re.M)
    src = re.sub(r"^export (const|class|function|let)", r"\1", src, flags=re.M)
    return src


def main(assets, out):
    parts, total = [], 0
    for name, fn, gz in ASSETS:
        raw = open(f"{assets}/{fn}", "rb").read()
        blob = gzip.compress(raw, 9) if gz else raw
        total += len(blob)
        if fn.endswith(".json") and not gz:
            parts.append(f"{name}: {raw.decode()}")
        else:
            parts.append(f'{name}: "{base64.b64encode(blob).decode()}"')
    js = ["const ASSETS = {\n" + ",\n".join(parts) + "\n};"]
    for m in MODULES:
        js.append(f"// ---- src/{m}\n" + strip_modules(open(f"{ROOT}/src/{m}").read()))
    html = open(f"{ROOT}/src/index.html").read().replace("{{JS}}", "\n".join(js))
    open(out, "w").write(html)
    print(f"{out}  {os.path.getsize(out)//1024} KB "
          f"(assets {total//1024} KB before base64)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
