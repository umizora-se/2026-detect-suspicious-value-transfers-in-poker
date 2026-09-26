#!/bin/bash
# hand-PU parameter search: retrain (full dev only), re-aggregate, quick AP_all of the pair model. Restores the shipped files at the end.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 SUBSAMPLE_FRAC=1.0 HPU_PSEUDO=0.3
W=../work
run() { name=$1; shift
  env "$@" python3 -u hand_pu.py 2>&1 | grep -E "hand PU OOF AUC" | head -1 | sed "s/^/[$name] /"
  python3 -u experiments.py quick dev_oof_v26.parquet 0.3 2>&1 | grep -E "^pseudo" | sed "s/^/[$name] /"; }
run "extra_trees" HPU_EXTRA=1
run "leaves15" HPU_LEAVES=15
run "leaves63_400" HPU_LEAVES=63 HPU_TREES=400
run "evw1" HPU_EVW=1.0
run "evw6" HPU_EVW=6.0
run "unl8000" HPU_UNL=8000
cp $W/bak_v29/handpu_*.parquet $W/
echo CHAIN_DONE
