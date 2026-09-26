#!/bin/bash
# D = hidden-card hand-PU (v30 files) + extra_trees 2000 trees + 10 seeds. Quick dev check first, then build, then restore.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 NO_HANDSEQ=1 NO_COND=1 NO_META=1
W=../work
cp $W/bak_pip/handpu_development.parquet $W/bak_pip/handpu_evaluation.parquet $W/bak_pip/handpu_train_oof.parquet $W/
python3 - <<'PY' 2>&1 | grep -vE "Warning|^suspected|^\{"
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
from experiments import run, PARAMS
L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
run("PIP hand-PU: base", pseudo_pos=True, params=L15)
run("PIP hand-PU: extra_trees 2000", pseudo_pos=True, params={**L15, "extra_trees": True, "n_estimators": 2000})
PY
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
LGB_EXTRA=1 LGB_TREES=2000 SEEDS=42,7,2024,11,99,3,17,101,555,2025 python3 -u make_submission.py 2>&1 | grep -E "^ovr blend|quantiles|top 12|^wrote|Traceback|Error"
cp $W/submission.csv $W/submission_v35.csv
cp $W/bak_v29/handpu_*.parquet $W/
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
echo CHAIN_DONE
