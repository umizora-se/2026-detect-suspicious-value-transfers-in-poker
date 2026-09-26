"""Single-property removals from the current 17 and single additions from the extra pool (paired, same folds)."""
import numpy as np, pandas as pd, time
import stage2_experiment as S
from stage2_experiment import stage2, ph, rel
from evidence import CONS_PROPS, map5_from_scores
from cons_expand import make_consensus, EXTRA
from config import WORK
t = time.time(); s1 = np.load(WORK / "stage1_oof_seeds.npy")[1]; et = np.load(WORK / "ranker_best_oof.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
def score(props):
    S.consensus = make_consensus(props); r, two = stage2(s1, K=12, trunc=10)
    return r["all"], round(map5_from_scores(ph, 0.5 * rn(two) + 0.5 * rn(et), rel), 4)
base = score(CONS_PROPS); print("current 17:", base, flush=True)
print("-- removals (two, blend):")
for c in CONS_PROPS:
    r = score([p for p in CONS_PROPS if p != c]); print(f"  -{c:22s} {r}  {'BETTER' if r[1] > base[1] + 0.002 else ''}", flush=True)
print("-- additions:")
for c in EXTRA:
    r = score(CONS_PROPS + [c]); print(f"  +{c:22s} {r}  {'BETTER' if r[1] > base[1] + 0.002 else ''}", flush=True)
