"""Which pair of final submissions generalises best? Simulate public(30%)/private(70%) splits of the 372 dev positive pairs.
Evidence variants = independent seed draws of the shipped pipeline (stage-1 base seeds x stage-2 seed x ET seeds) and their
rank-average. Kaggle scores the better of the two selected submissions on private."""
import numpy as np, pandas as pd
from config import WORK, SEED
from ranker_ablate import load, cv, BASE
from evidence import consensus, ap_at_5
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
ETp = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
s1 = {"A": np.load(WORK / "s1_base_nodir.npy"), "B": cv(ph, rel, F, seeds=(11, 99, 3))[1]}
et = {"A": np.load(WORK / "s1_et_nodir.npy"), "B": cv(ph, rel, F, params=ETp, seeds=(11, 99, 3))[1]}
draws = {}
for k in ("A", "B"):
    for s2 in (SEED, 7):
        _, two = stage2(s1[k], K=12, trunc=10, seeds=(s2,)); draws[f"{k}{s2}"] = 0.5 * rn(two) + 0.5 * rn(et[k])
names = list(draws); avg = np.mean([rn(draws[n]) for n in names], axis=0)
def per_pair_ap(score):
    d = ph[["pair_id", "hand_id", "started_at"]].assign(s=score).sort_values(["pair_id", "s", "started_at"], ascending=[True, False, True])
    return d.groupby("pair_id").head(5).groupby("pair_id").hand_id.apply(list).pipe(lambda t: pd.Series({p: ap_at_5(h, rel[p]) for p, h in t.items()}))
AP = pd.DataFrame({n: per_pair_ap(draws[n]) for n in names}); AP["AVG"] = per_pair_ap(avg)
print("dev MAP@5 per variant:", AP.mean().round(4).to_dict())
print("pairwise correlation of per-pair AP between single draws:", round(float(AP[names].corr().values[np.triu_indices(4, 1)].mean()), 3))
rng = np.random.RandomState(0); pairs = AP.index.values; n_pub = int(0.3 * len(pairs)); res = {k: [] for k in ("top-2 singles by public", "random 2 singles", "AVG + best single by public", "AVG only", "best single by public only")}
for it in range(4000):
    pub = rng.choice(len(pairs), n_pub, replace=False); m = np.zeros(len(pairs), bool); m[pub] = True
    pu = AP[m].mean(); pr = AP[~m].mean()
    order = pu[names].sort_values(ascending=False).index.tolist()
    res["top-2 singles by public"].append(max(pr[order[0]], pr[order[1]]))
    r2 = rng.choice(names, 2, replace=False); res["random 2 singles"].append(max(pr[r2[0]], pr[r2[1]]))
    res["AVG + best single by public"].append(max(pr["AVG"], pr[order[0]]))
    res["AVG only"].append(pr["AVG"]); res["best single by public only"].append(pr[order[0]])
print("\nexpected PRIVATE evidence MAP@5 by selection strategy (4000 splits):")
for k, v in res.items(): print(f"  {k:32s} mean {np.mean(v):.4f}   sd {np.std(v):.4f}")
base = np.mean(res["AVG only"]); print("\nLB-equivalent gain vs 'AVG only' (x0.2):", {k: round(0.2 * (np.mean(v) - base), 5) for k, v in res.items()})
