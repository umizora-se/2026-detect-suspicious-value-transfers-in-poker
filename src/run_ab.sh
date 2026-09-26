#!/bin/bash
# One end-to-end pass of the pipeline. $1 = POL flag (0 baseline / 1 with policy features), $2 = tag.
set -e
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8 NO_HANDSEQ=1 NO_COND=1 POL=$1
echo "===== pass $2 (POL=$1) ====="
SUBSAMPLE_FRAC=1.0 python3 -u features.py 2>&1 | grep -E "^(development|evaluation) \("
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg; SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 python3 -u features.py 2>&1 | grep -E "^development \("; done
SUBSAMPLE_FRAC=1.0 HPU_PSEUDO=0.3 python3 -u hand_pu.py 2>&1 | grep -E "OOF AUC|^done"
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg; SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 HPU_PSEUDO=0.3 python3 -u hand_pu.py 2>&1 | grep -E "^done"; done
HPU_PSEUDO=0.3 python3 -u hand_pu.py --score-eval 2>&1 | grep -v Warning | tail -1
python3 -u evidence.py 2>&1 | grep -E "lambdarank family|extra score"
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP"
python3 -u experiments.py quick dev_oof_v4.parquet 0.3 2>&1 | grep -E "^pseudo"
