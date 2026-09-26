#!/bin/bash
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6 NO_HANDSEQ=1 NO_COND=1 NO_META=1 NO_CT=1
EV_S1_SEEDS=42,7,2024,11,99,3 EV_S2_SEEDS=42,7,2024 python3 -u evidence.py 2>&1 | grep -E "lambdarank family|two-stage|^done"
OTHER_THR=0.2 OTHER_MIN_RISK=0.3 LGB_EXTRA=1 LGB_TREES=2000 SEEDS=42,7,2024,11,99,3,17,101,555,2025 python3 -u make_submission.py 2>&1 | grep -E "^ovr blend|quantiles|other_coordination|^wrote|Traceback|Error|Killed"
cp ../work/submission.csv ../work/submission_v46_base.csv
python3 -u assemble_final.py ../work/submission_v46_base.csv ../work/submission_v46.csv
echo CHAIN_DONE
