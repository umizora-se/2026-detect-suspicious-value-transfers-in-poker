#!/bin/bash
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 NO_HANDSEQ=1 NO_COND=1 NO_META=1
python3 -u evidence.py 2>&1 | grep -E "lambdarank family|two-stage|^done"
ls -la ../work/evidence_rankers_et.pkl
LGB_EXTRA=1 LGB_TREES=2000 SEEDS=42,7,2024,11,99,3,17,101,555,2025 python3 -u make_submission.py 2>&1 | grep -E "^ovr blend|quantiles|top 12|extra_trees stage-1|^wrote|Traceback|Error"
cp ../work/submission.csv ../work/submission_v39_base.csv
echo CHAIN_DONE
