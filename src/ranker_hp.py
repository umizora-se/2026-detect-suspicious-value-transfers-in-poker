"""Stage-1 LambdaRank hyper-parameter sweep and seed counts (paired, same folds)."""
import time, numpy as np, pandas as pd
from config import WORK, FAMILIES, SEED
from ranker_ablate import load, cv, BASE
t = time.time(); ph, rel, F, RELF = load()
base, oof_b = cv(ph, rel, F, seeds=(SEED, 7, 2024)); print(f"{'base 3 seeds (shipped)':40s}", base, f"{time.time()-t:.0f}s", flush=True)
V = {"leaves31 minchild20": {**BASE, "num_leaves": 31, "min_child_samples": 20},
     "leaves7": {**BASE, "num_leaves": 7},
     "1000 trees lr0.015": {**BASE, "n_estimators": 1000, "learning_rate": 0.015},
     "1500 trees lr0.01": {**BASE, "n_estimators": 1500, "learning_rate": 0.01},
     "colsample0.5": {**BASE, "colsample_bytree": 0.5},
     "colsample0.9": {**BASE, "colsample_bytree": 0.9},
     "lambda1": {**BASE, "reg_lambda": 1.0}, "lambda20": {**BASE, "reg_lambda": 20.0},
     "minchild15": {**BASE, "min_child_samples": 15}, "minchild80": {**BASE, "min_child_samples": 80},
     "extra_trees": {**BASE, "extra_trees": True},
     "rank_xendcg": {**BASE, "objective": "rank_xendcg"},
     "trunc5 3seeds": {**BASE, "lambdarank_truncation_level": 5},
     "subsample0.8": {**BASE, "subsample": 0.8, "subsample_freq": 1}}
for name, p in V.items():
    r, _ = cv(ph, rel, F, params=p, seeds=(SEED, 7, 2024)); print(f"{name:40s}", r, f"{time.time()-t:.0f}s", flush=True)
r, _ = cv(ph, rel, F, seeds=(SEED, 7, 2024, 11, 99, 3)); print(f"{'base 6 seeds':40s}", r, f"{time.time()-t:.0f}s", flush=True)
r, _ = cv(ph, rel, F, per_family=False, seeds=(SEED, 7, 2024)); print(f"{'general (no family split) 3 seeds':40s}", r, f"{time.time()-t:.0f}s", flush=True)
