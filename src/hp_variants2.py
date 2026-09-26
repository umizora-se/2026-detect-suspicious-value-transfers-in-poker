"""Second-round pair-model search around extra_trees (the v35 configuration)."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import numpy as np, pandas as pd
from experiments import run, PARAMS
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
base, _ = run("ET2000 (v35)", pseudo_pos=True, params=ET)
V = {"ET lr0.015 x4000": {**ET, "learning_rate": 0.015, "n_estimators": 4000},
     "ET 3000": {**ET, "n_estimators": 3000},
     "ET minchild15": {**ET, "min_child_samples": 15},
     "ET minchild60": {**ET, "min_child_samples": 60},
     "ET lambda1": {**ET, "reg_lambda": 1.0},
     "ET lambda20": {**ET, "reg_lambda": 20.0},
     "ET colsample0.4": {**ET, "colsample_bytree": 0.4},
     "ET colsample0.8": {**ET, "colsample_bytree": 0.8},
     "ET leaves31": {**ET, "num_leaves": 31},
     "ET leaves7 x3000": {**ET, "num_leaves": 7, "n_estimators": 3000},
     "ET path_smooth5": {**ET, "path_smooth": 5.0},
     "ET bynode0.5": {**ET, "feature_fraction_bynode": 0.5},
     "ET subsample0.6": {**ET, "subsample": 0.6, "subsample_freq": 1}}
for name, p in V.items():
    oof, r = run(name, pseudo_pos=True, params=p)
    print(f"   -> rank corr with ET2000 {pd.Series(oof).rank().corr(pd.Series(base).rank()):.4f}", flush=True)
