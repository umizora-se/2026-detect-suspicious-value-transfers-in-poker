#!/bin/bash
# v33 = rank-average of A (shipped hand-PU + meta, 10 seeds) and B (hidden-card hand-PU + meta, 10 seeds)
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 NO_HANDSEQ=1 NO_COND=1 SEEDS=42,7,2024,11,99,3,17,101,555,2025
W=../work
python3 -u make_submission.py 2>&1 | grep -E "^ovr blend|quantiles|^wrote|Traceback|Error"
cp $W/submission.csv $W/submission_v33a.csv
cp $W/bak_pip/handpu_development.parquet $W/bak_pip/handpu_evaluation.parquet $W/bak_pip/handpu_train_oof.parquet $W/
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
python3 -u make_submission.py 2>&1 | grep -E "^ovr blend|quantiles|^wrote|Traceback|Error"
cp $W/submission.csv $W/submission_v33b.csv
cp $W/bak_v29/handpu_*.parquet $W/
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
echo CHAIN_DONE
