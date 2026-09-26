#!/bin/bash
# confirm hand-PU num_leaves=15 with a second seed, then restore the shipped files
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 SUBSAMPLE_FRAC=1.0 HPU_PSEUDO=0.3
W=../work
HPU_LEAVES=15 HPU_SEED=7 python3 -u hand_pu.py 2>&1 | grep -E "hand PU OOF AUC" | head -1 | sed "s/^/[leaves15 seed7] /"
python3 -u experiments.py quick dev_oof_v26.parquet 0.3 2>&1 | grep -E "^pseudo" | sed "s/^/[leaves15 seed7] /"
HPU_LEAVES=15 HPU_TREES=1000 python3 -u hand_pu.py 2>&1 | grep -E "hand PU OOF AUC" | head -1 | sed "s/^/[leaves15 trees1000] /"
python3 -u experiments.py quick dev_oof_v26.parquet 0.3 2>&1 | grep -E "^pseudo" | sed "s/^/[leaves15 trees1000] /"
cp $W/bak_v29/handpu_*.parquet $W/
echo CHAIN_DONE
