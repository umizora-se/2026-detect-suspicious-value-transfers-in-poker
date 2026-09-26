#!/bin/bash
# preflop/postflop split of the partner-context deviations: rebuild pairhand -> pair features -> dev metrics
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 POLARS_MAX_THREADS=12 NO_HANDSEQ=1 NO_COND=1 NO_META=1 POL=1 POL_STREET=1
# pairhand already rebuilt (314 cols)
SUBSAMPLE_FRAC=1.0 python3 -u features.py 2>&1 | grep -E "^(development|evaluation) \("
for cfg in "0.66 1" "0.5 2" "0.8 3"; do set -- $cfg; SUBSAMPLE_FRAC=$1 SUBSAMPLE_SEED=$2 python3 -u features.py 2>&1 | grep -E "^development \("; done
python3 -u train_pair.py 2>&1 | grep -E "features|^\[all|BehaviorMAP" | tail -3
python3 -u experiments.py quick dev_oof_v26.parquet 0.3 2>&1 | grep -E "^pseudo"
echo CHAIN_DONE
