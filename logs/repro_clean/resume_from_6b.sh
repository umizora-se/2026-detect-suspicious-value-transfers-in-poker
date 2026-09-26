#!/bin/bash
# Clean-room verification, resumed: steps 1-6 (through the hand-PU subsamples) are already in ../work.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-6}
export NO_HANDSEQ=1 NO_COND=1 NO_META=1 NO_CT=1
W=../work
step () { echo; echo "===== $* ($(date -u +%H:%M:%S)) ====="; }

step "6/13 evaluation hand scores (chunked)"
HPU_PSEUDO=0.3 python3 -u hand_pu.py --score-eval

step "7/13 GRU hand-sequence model (GPU)"
python3 -u seq_hand.py --build --train --score-eval

step "8/13 evidence rankers, first pass"
python3 -u evidence.py

step "9/13 per-pair aggregates of the evidence-ranker hand scores"
python3 -u hand_scores.py

step "10/13 pair feature list and development out-of-fold risk"
python3 -u train_pair.py

step "11/13 partner-informed policy -> v30 member"
python3 -u policy_pair.py --build --hand
mkdir -p "$W/bak_shipped" && cp "$W"/handpu_development*.parquet "$W"/handpu_evaluation.parquet \
  "$W"/handpu_train_oof.parquet "$W"/handpu_eval_hands.parquet "$W/bak_shipped/"
HPU_PIP=1 SUBSAMPLE_FRAC=1.0 HPU_PSEUDO=0.3 python3 -u hand_pu.py
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg
  HPU_PIP=1 SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 HPU_PSEUDO=0.3 python3 -u hand_pu.py
done
HPU_PIP=1 HPU_PSEUDO=0.3 python3 -u hand_pu.py --score-eval
python3 -u train_pair.py
LGB_EXTRA=1 LGB_TREES=2000 SEEDS=42,7,2024,11,99,3,17,101,555,2025 python3 -u make_submission.py
cp "$W/submission.csv" "$W/submission_v30.csv"
cp "$W/bak_shipped"/*.parquet "$W/"
python3 -u train_pair.py

step "12/13 GRU evidence model (GPU)"
python3 -u seq_evidence.py

step "13/13 evidence rankers with v47's seed sets, then the submission"
EV_S1_SEEDS=11,99,3 EV_S2_SEEDS=7 python3 -u evidence.py
OTHER_THR=0.2 OTHER_MIN_RISK=0.3 LGB_EXTRA=1 LGB_TREES=2000 \
  SEEDS=42,7,2024,11,99,3,17,101,555,2025 python3 -u make_submission.py
cp "$W/submission.csv" "$W/submission_v47_base.csv"
python3 -u assemble_final.py "$W/submission_v47_base.csv" "$W/submission_v47.csv"

step "validation"
python3 -u verify_submission.py "$W/submission_v47.csv"
sha256sum "$W/submission_v47.csv"
