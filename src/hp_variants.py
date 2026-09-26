"""Pair-model hyper-parameter variants on the shipped configuration: AP_all and the OOF rank correlation with the base."""
import numpy as np, pandas as pd
from experiments import run, PARAMS, df, y
L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
base, _ = run("base leaves15", pseudo_pos=True, params=L15)
V = {"leaves31_lr0.02": {**L15, "num_leaves": 31, "learning_rate": 0.02, "min_child_samples": 30},
     "leaves7_2000": {**L15, "num_leaves": 7, "n_estimators": 2000},
     "colsample0.3": {**L15, "colsample_bytree": 0.3},
     "extra_trees": {**L15, "extra_trees": True},
     "minchild80_l20": {**L15, "min_child_samples": 80, "reg_lambda": 20.0},
     "subsample0.5": {**L15, "subsample": 0.5, "subsample_freq": 1}}
print("base params:", {k: PARAMS[k] for k in ("learning_rate", "colsample_bytree", "min_child_samples", "reg_lambda", "subsample")})
for name, p in V.items():
    oof, r = run(name, pseudo_pos=True, params=p)
    print(f"   -> rank corr with base {pd.Series(oof).rank().corr(pd.Series(base).rank()):.4f}", flush=True)
