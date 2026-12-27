#!/usr/bin/env bash
# Download the public data this project is built from.
#
#   bash tools/fetch.sh data/
#
# Nothing here is redistributed in this repository; everything is fetched from
# the original hosts.
set -euo pipefail
OUT=${1:-data}
mkdir -p "$OUT"
cd "$OUT"

echo "FlyWire FAFB v783 — synapse table (Princeton), ~275 MB"
curl -# -O https://storage.googleapis.com/flywire-data/codex/data/fafb/783/connections_princeton_no_threshold.csv.gz

echo "FlyWire cell-type annotations (Schlegel et al. 2024), ~32 MB"
curl -# -O https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv

echo "SignverOD — scanned documents with signature / initials / date / redaction boxes, ~510 MB"
mkdir -p so
curl -# -L -o so/0.parquet https://huggingface.co/datasets/ondrs/signverod/resolve/main/data/train-00000-of-00002.parquet
curl -# -L -o so/1.parquet https://huggingface.co/datasets/ondrs/signverod/resolve/main/data/train-00001-of-00002.parquet

echo
echo "The neuron skeletons for the 3-D view are fetched by tools/export_brain3d.py."
echo
echo "Done. Next: python3 tools/prepare_pages.py $OUT"
