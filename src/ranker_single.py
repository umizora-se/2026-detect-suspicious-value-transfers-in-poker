"""Three ways to use the behaviour family in the evidence ranker:
per-family models (current), one model ignoring the family, one model with the family as a feature.
The middle ground has never been tested.
"""
import numpy as np, pandas as pd, lightgbm as lgb, time
from sklearn.model_selection import GroupKFold
from config import FAMILIES, SEED
from evidence import map5_from_scores
from ranker_ablate import load, BASE

ph, rel, F, RELF = load()
y = ph.y.values.astype(int); grp = ph.pair_id.values
fam1 = pd.get_dummies(ph.behavior_family).reindex(columns=FAMILIES, fill_value=0).values.astype(np.float32)


def cv(name, feats, per_family, add_fam=False, params=BASE):
    t = time.time()
    X = ph[feats].values.astype(np.float32)
    if add_fam:
        X = np.hstack([X, fam1])
    oof = np.zeros(len(ph))
    groups = FAMILIES if per_family else ["all"]
    for f in groups:
        mk = np.ones(len(ph), bool) if f == "all" else (ph.behavior_family == f).values
        idx = np.where(mk)[0]
        for tr, va in GroupKFold(5).split(X[idx], y[idx], grp[idx]):
            tri = idx[tr]; tri = tri[np.argsort(grp[tri], kind="stable")]
            _, cnt = np.unique(grp[tri], return_counts=True)
            oof[idx[va]] = lgb.LGBMRanker(**params).fit(X[tri], y[tri], group=cnt).predict(X[idx[va]])
    r = {"all": round(map5_from_scores(ph, oof, rel), 4)}
    for f in FAMILIES:
        mk = ph.behavior_family == f
        r[f[:4]] = round(map5_from_scores(ph[mk], oof[mk], rel), 4)
    print(f"{name:44s} {r}  {time.time()-t:.0f}s", flush=True)
    return oof


if __name__ == "__main__":
    a = cv("per-family models (current)", F, True)
    b = cv("single model, no family info", F, False)
    c = cv("single model + family one-hot", F, False, add_fam=True)
    d = cv("single model + family, 1000 trees", F, False, add_fam=True, params={**BASE, "n_estimators": 1000, "learning_rate": 0.015})
    g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
    for w in [0.3, 0.5]:
        s = (1 - w) * rn(a) + w * rn(c)
        print(f"{'blend per-family / single+fam w=' + str(w):44s} {{'all': {map5_from_scores(ph, s, rel):.4f}}}")
