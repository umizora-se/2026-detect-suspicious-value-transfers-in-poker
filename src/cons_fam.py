"""(b) family-specific consensus property subsets (backward elimination per family on that family's MAP@5);
   (c) stage-2 K-ensemble (rank-average of K=10/12/15 second stages)."""
import numpy as np, pandas as pd
from config import WORK, SEED, FAMILIES
from ranker_ablate import load
from evidence import CONS_PROPS, map5_from_scores
import stage2_experiment as S
from stage2_experiment import stage2
from cons_expand import make_consensus
ph, rel, F, RELF = load(); S.ph = ph
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s, m=None: round(map5_from_scores(ph if m is None else ph[m], s if m is None else s[m], rel), 4)
S.consensus = make_consensus(CONS_PROPS)
twos = {}
for K in (10, 12, 15):
    _, twos[K] = stage2(s1, K=K, trunc=10)
print("(c) K-ensemble:", {"K12": ev(0.5 * rn(twos[12]) + 0.5 * rn(et)), "K10+K12": ev(0.5 * (0.5 * rn(twos[10]) + 0.5 * rn(twos[12])) + 0.5 * rn(et)),
                          "K10+12+15": ev(0.5 * (rn(twos[10]) + rn(twos[12]) + rn(twos[15])) / 3 + 0.5 * rn(et))}, flush=True)
print("(b) per-family backward elimination (blend MAP@5 on that family; base first):")
base_two = twos[12]; base_bl = 0.5 * rn(base_two) + 0.5 * rn(et)
for f in FAMILIES:
    m = (ph.behavior_family == f).values; b = ev(base_bl, m); worst = []
    for c in CONS_PROPS:
        S.consensus = make_consensus([p for p in CONS_PROPS if p != c]); _, two = stage2(s1, K=12, trunc=10)
        v = ev(0.5 * rn(two) + 0.5 * rn(et), m)
        if v > b + 0.003: worst.append((c, v))
    print(f"  {f:22s} base {b}  removals that help by >0.003: {worst}", flush=True)
