#!/bin/bash
# Reproduce the selected submission v47 from the eight competition files.
#
# Run from this directory:  bash reproduce_v47.sh
# Expects the competition data in ../data and writes every intermediate to ../work.
# Resource envelope of the historical run: 20 GB RAM, 8 CPU threads, ~6 h wall clock.
# A CUDA GPU is required for the two sequence models (steps 7 and 11); see REPRODUCE.md
# for how to skip them, which changes the evidence feature set and therefore the output.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-8}
export NO_HANDSEQ=1 NO_COND=1 NO_META=1 NO_CT=1     # feature groups evaluated during development and not used by v47
W=../work
step () { echo; echo "===== $* ($(date -u +%H:%M:%S)) ====="; }

# resume: steps 1-5 already completed in this directory

step "6/13 hand-level PU model (shipped variant) + per-pair aggregates"
SUBSAMPLE_FRAC=1.0 HPU_PSEUDO=0.3 python3 -u hand_pu.py
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg
  SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 HPU_PSEUDO=0.3 python3 -u hand_pu.py
done
HPU_PSEUDO=0.3 python3 -u hand_pu.py --score-eval

step "7/13 GRU hand-sequence model (GPU)"
python3 -u seq_hand.py

step "8/13 evidence rankers, first pass (needed by hand_scores.py)"
python3 -u evidence.py

step "9/13 per-pair aggregates of the evidence-ranker hand scores"
python3 -u hand_scores.py

step "10/13 pair feature list and development out-of-fold risk"
python3 -u train_pair.py

# --- 4. the v30 ensemble member -----------------------------------------------------------------
# v47's risk is the within-population rank average of the main pair model and v30, a second build
# whose hand-level PU model also sees the partner's hole cards (policy_pair.py).
step "11/13 partner-informed policy (hidden-card likelihood ratio) -> v30 member"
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
cp "$W/bak_shipped"/*.parquet "$W/"          # restore the shipped hand-PU outputs
python3 -u train_pair.py

step "12/13 GRU evidence model (GPU; uses work/eval_scores.parquet written by step 11)"
python3 -u seq_evidence.py

# --- 5. the selected submission ------------------------------------------------------------------
step "13/13 evidence rankers with v47's seed sets, then the submission"
EV_S1_SEEDS=11,99,3 EV_S2_SEEDS=7 python3 -u evidence.py
OTHER_THR=0.2 OTHER_MIN_RISK=0.3 LGB_EXTRA=1 LGB_TREES=2000 \
  SEEDS=42,7,2024,11,99,3,17,101,555,2025 python3 -u make_submission.py
cp "$W/submission.csv" "$W/submission_v47_base.csv"
python3 -u assemble_final.py "$W/submission_v47_base.csv" "$W/submission_v47.csv"

step "validation"
python3 -u verify_submission.py "$W/submission_v47.csv"
echo
echo "submission written to $W/submission_v47.csv"
echo "expected sha256 of the selected file: see REPRODUCE.md"
sha256sum "$W/submission_v47.csv"
