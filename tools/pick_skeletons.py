"""Choose which neurons to draw, and write the list of IDs to download.

Usage: python3 tools/pick_skeletons.py <raw_dir>

Writes <raw_dir>/sksel.json (root id -> label) and <raw_dir>/skids.txt. The
skeletons themselves are fetched with the xargs line printed by tools/fetch.sh.
"""
import json
import re
import sys

import numpy as np
import pandas as pd


def main(raw):
    ann = pd.read_csv(f"{raw}/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    ann = ann[ann.side == "right"]
    rng = np.random.default_rng(0)
    sel = []

    kc = ann[ann.cell_class == "Kenyon_Cell"]
    for sub in kc.cell_type.value_counts().index[:5]:
        ids = kc[kc.cell_type == sub].root_id.values
        sel += [(str(i), f"KC:{sub}") for i in rng.choice(ids, min(8, len(ids)), replace=False)]

    mbon = ann[ann.cell_class == "MBON"]
    for t in ["MBON01", "MBON11", "MBON14", "MBON12", "MBON18", "MBON07",
              "MBON09", "MBON02", "MBON13", "MBON03", "MBON05", "MBON22"]:
        x = mbon[mbon.cell_type == t]
        if len(x):
            sel.append((str(x.root_id.iloc[0]), f"MBON:{t}"))

    pn = ann[(ann.cell_class == "ALPN") & (ann.cell_sub_class == "uniglomerular")]
    for i in rng.choice(pn.root_id.values, 16, replace=False):
        sel.append((str(i), "PN:" + str(pn[pn.root_id == i].cell_type.iloc[0])))

    for name in ("APL", "DPM"):
        x = ann[ann.cell_type == name]
        if len(x):
            sel.append((str(x.root_id.iloc[0]), name))

    dan = ann[ann.cell_class == "DAN"]
    for i in rng.choice(dan.root_id.values, 8, replace=False):
        sel.append((str(i), "DAN:" + str(dan[dan.root_id == i].cell_type.iloc[0])))

    json.dump(sel, open(f"{raw}/sksel.json", "w"))
    open(f"{raw}/skids.txt", "w").write("\n".join(i for i, _ in sel))
    print(f"{len(sel)} neurons listed in {raw}/skids.txt")


if __name__ == "__main__":
    main(sys.argv[1])
