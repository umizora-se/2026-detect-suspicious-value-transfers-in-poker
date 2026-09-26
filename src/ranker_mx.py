"""Per-hand maxima features (EV_MX=1) with the base and extra_trees rankers."""
import os; os.environ["EV_MX"] = "1"
import time, numpy as np
from config import SEED
from ranker_ablate import load, cv, BASE
t = time.time(); ph, rel, F, RELF = load(); print("features", len(F), flush=True)
S3 = (SEED, 7, 2024)
for name, p in {"base + MX": BASE, "ET + MX": {**BASE, "extra_trees": True}, "ET leaves7 + MX": {**BASE, "extra_trees": True, "num_leaves": 7}}.items():
    r, _ = cv(ph, rel, F, params=p, seeds=S3); print(f"{name:30s}", r, f"{time.time()-t:.0f}s", flush=True)
