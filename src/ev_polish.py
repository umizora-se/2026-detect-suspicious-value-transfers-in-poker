import numpy as np, pandas as pd
from config import WORK, SEED
from stage2_experiment import stage2, ph, rel
from evidence import map5_from_scores
s1_base = np.load(WORK / "stage1_oof_seeds.npy")[1]; et = np.load(WORK / "ranker_best_oof.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
for K in (12, 15, 20):
    for seeds in ((SEED,), (SEED, 7, 2024)):
        _, two = stage2(s1_base, K=K, trunc=10, seeds=seeds)
        print(f"K={K:2d} s2seeds={len(seeds)}  two={ev(two)}  blend w_et:", {w: ev((1 - w) * rn(two) + w * rn(et)) for w in (0.4, 0.5, 0.6)}, flush=True)
