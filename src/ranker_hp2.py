"""Stage-1 ranker: extra_trees combinations, then the per-hand maxima features (EV_MX) on the best config, then stage 2."""
import os, sys, time, numpy as np, pandas as pd
from config import WORK, FAMILIES, SEED
from ranker_ablate import load, cv, BASE
t = time.time(); ph, rel, F, RELF = load()
S3 = (SEED, 7, 2024)
ET = {**BASE, "extra_trees": True}
V = {"ET": ET, "ET leaves7": {**ET, "num_leaves": 7}, "ET trunc5": {**ET, "lambdarank_truncation_level": 5},
     "ET colsample0.5": {**ET, "colsample_bytree": 0.5}, "ET 1000 trees": {**ET, "n_estimators": 1000},
     "ET 1000 trees lr0.02": {**ET, "n_estimators": 1000, "learning_rate": 0.02},
     "ET leaves7 1000 trees": {**ET, "num_leaves": 7, "n_estimators": 1000},
     "ET leaves7 trunc5 colsample0.5": {**ET, "num_leaves": 7, "lambdarank_truncation_level": 5, "colsample_bytree": 0.5},
     "ET leaves31": {**ET, "num_leaves": 31, "min_child_samples": 20}}
res = {}
for name, p in V.items():
    r, oof = cv(ph, rel, F, params=p, seeds=S3); res[name] = (r["all"], p, oof); print(f"{name:36s}", r, f"{time.time()-t:.0f}s", flush=True)
best = max(res, key=lambda k: res[k][0]); print("BEST:", best, res[best][0], flush=True)
np.save(WORK / "ranker_best_oof.npy", res[best][2]); import json; json.dump(res[best][1], open(WORK / "ranker_best_params.json", "w"))
