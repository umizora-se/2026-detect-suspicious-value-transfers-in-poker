#!/bin/bash
# 3-seed bagged hand-PU: dev check first (full), then the rest of the pipeline and a v37 build
cd "$(dirname "$0")"
while ! grep -q CHAIN_DONE ../logs/hpu_confirm.log; do sleep 30; done
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 HPU_PSEUDO=0.3 HPU_SEEDS=42,7,2024 NO_HANDSEQ=1 NO_COND=1 NO_META=1
W=../work
SUBSAMPLE_FRAC=1.0 python3 -u hand_pu.py 2>&1 | grep -E "hand PU OOF AUC|^done" | sed "s/^/[bag3] /"
python3 -u experiments.py quick dev_oof_v26.parquet 0.3 2>&1 | grep -E "^pseudo" | sed "s/^/[bag3] /"
echo DEV_CHECK_DONE
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg; SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 python3 -u hand_pu.py 2>&1 | grep -E "^done"; done
python3 -u hand_pu.py --score-eval 2>&1 | grep -v Warning | tail -1
python3 -u evidence.py 2>&1 | grep -E "lambdarank family|two-stage"
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
LGB_EXTRA=1 LGB_TREES=2000 SEEDS=42,7,2024,11,99,3,17,101,555,2025 python3 -u make_submission.py 2>&1 | grep -E "^ovr blend|quantiles|top 12|^wrote|Traceback|Error"
cp $W/submission.csv $W/submission_v37.csv
echo CHAIN_DONE
