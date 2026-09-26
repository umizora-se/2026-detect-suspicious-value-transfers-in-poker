#!/bin/bash
# ensemble member C: shipped features, hand-PU retrained with seed 7, pair model with a fresh set of 10 seeds (risk only)
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 NO_HANDSEQ=1 NO_COND=1 NO_META=1 HPU_PSEUDO=0.3 HPU_SEED=7
W=../work
SUBSAMPLE_FRAC=1.0 python3 -u hand_pu.py 2>&1 | grep -E "OOF AUC=|^done" | head -2
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg; SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 python3 -u hand_pu.py 2>&1 | grep -E "^done"; done
python3 -u hand_pu.py --score-eval 2>&1 | grep -v Warning | tail -1
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
SEEDS=1,2,3,4,5,6,8,9,10,12 python3 -u make_submission.py --no-evidence 2>&1 | grep -E "^ovr blend|quantiles|^wrote|Traceback|Error"
cp $W/submission.csv $W/submission_v34c.csv
cp $W/bak_v29/handpu_*.parquet $W/
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
echo CHAIN_DONE
