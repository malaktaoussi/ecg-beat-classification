#!/usr/bin/env bash
# Re-generate the notebook from the script and execute it (all figures/tables are rewritten).
set -e
cd "$(dirname "$0")"
jupytext --to ipynb notebooks/ECG_beat_classification.py -o notebooks/ECG_beat_classification.ipynb
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=7200 notebooks/ECG_beat_classification.ipynb
echo "Done. Figures in results/figures, tables in results/tables."
