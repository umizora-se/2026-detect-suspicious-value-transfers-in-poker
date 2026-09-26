"""Blend of the shipped two-stage score (base stage 1 + consensus stage 2) with the extra_trees stage-1 score."""
import numpy as np, pandas as pd
from config import WORK, SEED
from stage2_experiment import stage2, ph, rel
from evidence import map5_from_scores
s1_base = np.load(WORK / "stage1_oof_seeds.npy")[1]; s1_et = np.load(WORK / "ranker_best_oof.npy")
r, comb = stage2(s1_base, K=12, trunc=10); print("two-stage (shipped)     ", r)
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
print("ET stage-1 alone         ", round(map5_from_scores(ph, s1_et, rel), 4))
for w in (0.3, 0.5, 0.7):
    s = (1 - w) * rn(comb) + w * rn(s1_et); print(f"blend w_ET={w}            ", round(map5_from_scores(ph, s, rel), 4))
# stage 2 fed with the blended stage-1 (base+ET) shortlist score
s1_mix = 0.5 * rn(s1_base) + 0.5 * rn(s1_et)
r, _ = stage2(s1_mix, K=12, trunc=10); print("stage 2 on blended stage-1", r)
r, _ = stage2(s1_mix, K=12, trunc=10, seeds=(SEED, 7, 2024)); print("stage 2 on blended, 3 seeds", r)
