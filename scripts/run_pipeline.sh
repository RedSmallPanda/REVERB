#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/reverb.yaml}"
export PYTHONPATH=src

python -m reverb.s01_ingest             --config "$CONFIG"
python -m reverb.s02_add_constraints    --config "$CONFIG"
python -m reverb.s03_reverse            --config "$CONFIG"
python -m reverb.s04_sample_and_recover --config "$CONFIG"
python -m reverb.s05_export_dpo         --config "$CONFIG"
