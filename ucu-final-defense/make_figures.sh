#!/usr/bin/env bash
# Rebuild every figure from the CSVs. Run from anywhere: bash ucu-final-defense/make_figures.sh
# Needs pandas + matplotlib; figures use Fira Sans if it is installed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
S="$HERE/scripts"
RQ1="$HERE/data/rq1_llama_drift_by_layer.csv"
RQ2="$REPO/results/rq2/all_runs.csv"
EDITS="$REPO/results/rq3/pooled/edits.csv"
BRACKETS="$REPO/results/rq3/pooled/brackets.csv"

cd "$HERE/figures/poster"
python "$S/data_bar.py"
python "$S/rq1_drift_gender.py" "$RQ1"
python "$S/rq1_drift.py" "$RQ1"
python "$S/rq2_depth.py" "$RQ2"
python "$S/rq3_edit.py" "$EDITS"

cd "$HERE/figures/slides"
python "$S/rq2_grid.py" "$RQ2"
python "$S/rq3_grid.py" "$EDITS"
python "$S/rq3_dumbbell.py" "$BRACKETS"

# The poster includes figs/*.pdf next to poster.tex
cp "$HERE"/figures/poster/*.pdf "$HERE/poster/figs/"
echo "done"
