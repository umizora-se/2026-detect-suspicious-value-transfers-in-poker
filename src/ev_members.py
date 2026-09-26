"""More stage-1 members for the evidence blend: extra_trees variants and a binary extra_trees classifier."""
import time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import WORK, FAMILIES, SEED
from ranker_ablate import load, cv, BASE
from stage2_experiment import stage2
from evidence import map5_from_scores
t = time.time(); ph, rel, F, RELF = load()
S3 = (SEED, 7, 2024); g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
s1_base = np.load(WORK / "stage1_oof_seeds.npy")[1]; _, two = stage2(s1_base, K=12, trunc=10); et = np.load(WORK / "ranker_best_oof.npy")
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
print("v39 blend:", ev(0.5 * rn(two) + 0.5 * rn(et)), flush=True)
ET = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
members = {}
for name, p in {"et_l31": {**ET, "num_leaves": 31, "min_child_samples": 20}, "et_cs03": {**ET, "colsample_bytree": 0.3},
                "et_l7_1000": {**ET, "num_leaves": 7, "n_estimators": 1000}, "et_trunc20": {**ET, "lambdarank_truncation_level": 20}}.items():
    r, oof = cv(ph, rel, F, params=p, seeds=S3); members[name] = oof; print(f"{name:12s} alone {r['all']}  in blend (two/et/new .4/.3/.3): {ev(0.4 * rn(two) + 0.3 * rn(et) + 0.3 * rn(oof))}", f"{time.time()-t:.0f}s", flush=True)
# binary extra_trees classifier per family (3 seeds)
X = ph[F].values.astype(np.float32); y = ph.y.values.astype(int)
oof_c = np.zeros(len(ph))
for f in FAMILIES:
    idx = np.where((ph.behavior_family == f).values)[0]
    for tr, va in GroupKFold(5).split(X[idx], y[idx], g[idx]):
        p = np.zeros(len(va))
        for sd in S3:
            m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, colsample_bytree=0.5, extra_trees=True,
                                   reg_lambda=5.0, subsample=0.8, subsample_freq=1, n_jobs=8, verbose=-1, random_state=sd).fit(X[idx[tr]], y[idx[tr]])
            p += m.predict_proba(X[idx[va]])[:, 1]
        oof_c[idx[va]] = p / 3
members["et_clf"] = oof_c
print(f"{'et_clf':12s} alone {ev(oof_c)}  in blend (two/et/clf .4/.3/.3): {ev(0.4 * rn(two) + 0.3 * rn(et) + 0.3 * rn(oof_c))}", flush=True)
np.save(WORK / "ev_members.npy", np.vstack([members[k] for k in members])); print("saved", list(members))
allm = rn(two) + rn(et) + sum(rn(members[k]) for k in members)
print("equal-weight all members:", ev(allm))
