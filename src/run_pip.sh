#!/bin/bash
# v30 chain: hand-PU with hidden-card hand features (full already built) -> subs -> eval hands -> evidence -> submission
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 NO_HANDSEQ=1 NO_COND=1 HPU_PIP=1 HPU_PSEUDO=0.3
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg; SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 python3 -u hand_pu.py 2>&1 | grep -E "^done"; done
python3 -u hand_pu.py --score-eval 2>&1 | grep -v Warning | tail -1
python3 -u evidence.py 2>&1 | grep -E "lambdarank family|two-stage"
python3 -u train_pair.py 2>&1 | grep -E "^\[all|BehaviorMAP" | tail -3
python3 -u make_submission.py 2>&1 | grep -E "^ovr blend|quantiles|top 12|^wrote|Traceback"
