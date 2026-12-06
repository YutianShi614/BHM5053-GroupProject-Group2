#!/usr/bin/env bash
# Reproduce every number, chart and table used in the report and the presentation.
# English only; takes about two minutes on a laptop CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -r code/requirements.txt
python3 code/generate_data.py        # -> code/data/claims_synthetic.csv, results_simple/data_dictionary.csv
python3 code/simple_pipeline.py      # -> results_simple/*, figures_simple/*
echo "done: results_simple/results.json, figures_simple/*.png"
