"""Export both mushroom bodies of the FlyWire v783 connectome to JSON.

Usage: python3 tools/export_connectome.py <raw_dir> <out.json>

<raw_dir> must hold the files fetched by tools/fetch.sh:
  connections_princeton_no_threshold.csv.gz   (FlyWire v783, Princeton synapse table)
  Supplemental_file1_neuron_annotations.tsv   (Schlegel et al. 2024 annotations)

Nothing is invented here. Every number written out is either a synapse count
or a root ID taken from those two files.
"""
import json
import os
import re
import sys

import pandas as pd

raw, out = sys.argv[1], sys.argv[2]
ann = pd.read_csv(f"{raw}/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)


def group(r):
    """Assign a neuron to a role in the olfactory learning circuit."""
    if r.cell_class == "ALPN" and r.cell_sub_class == "uniglomerular":
        return "PN"
    if r.cell_class == "Kenyon_Cell":
        return "KC"
    if r.cell_class == "MBON":
        return "MBON"
    if r.cell_class == "DAN" and re.match(r"PPL10\d", str(r.cell_type)):
        return "PPL1"
    if r.cell_class == "DAN" and str(r.cell_type).startswith("PAM"):
        return "PAM"
    if r.cell_type == "APL":
        return "APL"
    return None


ann["g"] = ann.apply(group, axis=1)
neu = ann[ann.g.notna()].drop_duplicates("root_id").set_index("root_id")

cache = f"{raw}/con.parquet"
if os.path.exists(cache):
    con = pd.read_parquet(cache)
else:
    con = pd.read_csv(f"{raw}/connections_princeton_no_threshold.csv.gz")
    con.to_parquet(cache)

con = con[con.pre_root_id.isin(neu.index) & con.post_root_id.isin(neu.index)]
con = con[con.pre_root_id != con.post_root_id]
edge = con.groupby(["pre_root_id", "post_root_id"], as_index=False).syn_count.sum()
edge.columns = ["a", "b", "s"]
edge["ga"] = edge.a.map(neu.g)
edge["gb"] = edge.b.map(neu.g)

glom = neu[neu.g == "PN"].cell_type.str.split("_").str[0]   # DA1_lPN -> DA1
gloms = sorted(glom.unique())
gidx = {g: i for i, g in enumerate(gloms)}
sign = neu.top_nt.map(lambda t: -1 if t == "gaba" else 1)   # GABAergic PNs inhibit

halves = []
for side in ("left", "right"):
    kc = neu[(neu.g == "KC") & (neu.side == side)]
    pk = edge[(edge.ga == "PN") & edge.b.isin(kc.index)]
    kc = kc.loc[sorted(set(pk.b))]                          # KCs with olfactory input
    kidx = {k: i for i, k in enumerate(kc.index)}
    pk = pk.assign(k=pk.b.map(kidx), g=pk.a.map(glom).map(gidx), v=pk.s * pk.a.map(sign))
    pk = pk.groupby(["k", "g"], as_index=False).v.sum()
    pk = pk[pk.v != 0]

    km = edge[edge.a.isin(kc.index) & (edge.gb == "MBON")]
    tot = km.groupby("b").s.sum()
    mb = sorted(tot[tot >= 100].index)                      # MBONs this half actually drives
    midx = {m: i for i, m in enumerate(mb)}
    km = km[km.b.isin(mb)]

    dan = (edge[edge.ga.isin(["PAM", "PPL1"]) & edge.b.isin(mb)]
           .pivot_table(index="b", columns="ga", values="s", aggfunc="sum", fill_value=0)
           .reindex(mb, fill_value=0))
    for col in ("PAM", "PPL1"):
        if col not in dan:
            dan[col] = 0

    apl = neu[(neu.g == "APL") & (neu.side == side)].index[0]
    k2a = edge[edge.b == apl].set_index("a").s.reindex(kc.index, fill_value=0)
    a2k = edge[edge.a == apl].set_index("b").s.reindex(kc.index, fill_value=0)

    halves.append(dict(
        side=side,
        kc=[str(i) for i in kc.index],
        kcType=kc.cell_type.fillna("KC").tolist(),
        pk=[pk.k.tolist(), pk.g.tolist(), [int(v) for v in pk.v]],
        km=[km.a.map(kidx).tolist(), km.b.map(midx).tolist(), [int(s) for s in km.s]],
        k2a=[int(v) for v in k2a], a2k=[int(v) for v in a2k], apl=str(apl),
        mbon=[dict(id=str(m), type=str(neu.cell_type[m]), nt=str(neu.top_nt[m]),
                   pam=int(dan.PAM[m]), ppl1=int(dan.PPL1[m]), kc=int(tot[m])) for m in mb],
    ))
    print(f"{side}: KC {len(kc)}  MBON {len(mb)}  PN->KC {len(pk)}  "
          f"KC->MBON {len(km)} ({int(km.s.sum())} synapses)")

json.dump(dict(source="FlyWire FAFB v783 (Princeton synapse table) + Schlegel et al. 2024 annotations",
               glomeruli=gloms, nPN=int((neu.g == "PN").sum()),
               nPAM=int((neu.g == "PAM").sum()), nPPL1=int((neu.g == "PPL1").sum()),
               halves=halves), open(out, "w"))
print("wrote", out)
