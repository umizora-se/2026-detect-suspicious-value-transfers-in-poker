"""Re-tune the stage-2 shortlist size / truncation now that the consensus is stronger (22 properties)."""
import numpy as np, pandas as pd
from config import WORK, SEED
from ranker_ablate import load
from evidence import CONS_PROPS, map5_from_scores, consensus
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
for K in (10, 12, 15, 20):
    for trunc in (5, 10):
        out = []
        for seeds in ((SEED,), (11, 99, 3)):
            r, two = stage2(s1, K=K, trunc=trunc, seeds=seeds); out.append((r["all"], ev(0.5 * rn(two) + 0.5 * rn(et)), ev(0.6 * rn(two) + 0.4 * rn(et))))
        print(f"K={K:2d} trunc={trunc:2d}  (two, blend.5, blend.4): {out[0]}  {out[1]}", flush=True)
