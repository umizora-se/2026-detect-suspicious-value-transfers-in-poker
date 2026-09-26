"""Stage 2 on top of the extra_trees stage 1 (OOF saved by ranker_hp2.py)."""
import numpy as np, json
from config import WORK, SEED
from stage2_experiment import stage2, BASE
s1 = np.load(WORK / "ranker_best_oof.npy"); print("stage-1 params:", json.load(open(WORK / "ranker_best_params.json")))
ET = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
for name, kw in {"s2 base K12 t10": dict(K=12, trunc=10), "s2 base K12 t10 3seed": dict(K=12, trunc=10, seeds=(SEED, 7, 2024)),
                 "s2 ET K12 t10": dict(K=12, trunc=10, params=ET), "s2 ET K12 t10 3seed": dict(K=12, trunc=10, params=ET, seeds=(SEED, 7, 2024)),
                 "s2 ET K10 t10": dict(K=10, trunc=10, params=ET), "s2 ET K15 t10": dict(K=15, trunc=10, params=ET),
                 "s2 ET K12 t5": dict(K=12, trunc=5, params=ET)}.items():
    r, _ = stage2(s1, **kw); print(f"{name:28s}", r, flush=True)
