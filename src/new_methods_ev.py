"""Untried evidence methods: (a) kNN member, (b) XGBoost rank:map (GPU), (c) stage-2 classifier, (d) stage-2 fold-bagging."""
import time, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from config import WORK, SEED, FAMILIES
from ranker_ablate import load, cv, BASE
from evidence import map5_from_scores, consensus, STAGE2_K
import stage2_experiment as S
from stage2_experiment import stage2
t = time.time(); ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
S3 = (SEED, 7, 2024); g = ph.pair_id.values; fam = ph.behavior_family.values; y = ph.y.values.astype(int)
rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values; ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy"); _, two = stage2(s1, K=12, trunc=10)
cur = 0.5 * rn(two) + 0.5 * rn(et); print("current blend:", ev(cur), flush=True)
X = ph[F].values.astype(np.float32); Z = np.nan_to_num((X - X.mean(0)) / (X.std(0) + 1e-6)).clip(-6, 6)
# (a) kNN: distance-weighted evidence rate among the 30 nearest training hands of the same family (other pairs only)
knn = np.zeros(len(ph))
for f in FAMILIES:
    idx = np.where(fam == f)[0]
    for tr, va in GroupKFold(5).split(idx, y[idx], g[idx]):
        nn = NearestNeighbors(n_neighbors=30).fit(Z[idx[tr]]); dist, nb = nn.kneighbors(Z[idx[va]])
        w = 1 / (dist + 1e-3); knn[idx[va]] = (w * y[idx[tr]][nb]).sum(1) / w.sum(1)
print(f"(a) kNN alone {ev(knn)}  blend +kNN .15: {ev(0.85 * cur + 0.15 * rn(knn))}  .3: {ev(0.7 * cur + 0.3 * rn(knn))}  {time.time()-t:.0f}s", flush=True)
# (b) XGBoost rank:map on GPU
def cv_xgb(params):
    oof = np.zeros(len(ph))
    for f in FAMILIES:
        idx = np.where(fam == f)[0]
        for tr, va in GroupKFold(5).split(X[idx], y[idx], g[idx]):
            tri = idx[tr]; tri = tri[np.argsort(g[tri], kind="stable")]; qid = pd.factorize(g[tri])[0]; p = np.zeros(len(va))
            for sd in S3:
                p += xgb.XGBRanker(**{**params, "random_state": sd}).fit(X[tri], y[tri], qid=qid).predict(X[idx[va]])
            oof[idx[va]] = p / 3
    return oof
xp = dict(device="cuda", tree_method="hist", n_jobs=4, verbosity=0, objective="rank:map", n_estimators=500, learning_rate=0.03, max_leaves=15,
          grow_policy="lossguide", max_depth=0, min_child_weight=40, colsample_bytree=0.5, reg_lambda=5.0)
xm = cv_xgb(xp); print(f"(b) xgb rank:map alone {ev(xm)}  blend +xgbmap .2: {ev(0.8 * cur + 0.2 * rn(xm))}  {time.time()-t:.0f}s", flush=True)
# (c) stage-2 as an extra_trees CLASSIFIER on the shortlist with consensus features (rank-averaged with the ranker stage 2)
d = ph.copy(); d["s1"] = s1; d["rk1"] = d.groupby("pair_id").s1.rank(ascending=False, method="first"); sl = d[d.rk1 <= 12].copy()
C, CF = consensus(sl); sl = pd.concat([sl, C], axis=1); feats2 = list(F) + CF
X2 = sl[feats2].values.astype(np.float32); y2 = sl.y.values.astype(int); g2 = sl.pair_id.values; f2 = sl.behavior_family.values
oof2 = np.full(len(sl), np.nan)
for f in FAMILIES:
    idx = np.where(f2 == f)[0]
    for tr, va in GroupKFold(5).split(X2[idx], y2[idx], g2[idx]):
        p = np.zeros(len(va))
        for sd in S3:
            p += lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, colsample_bytree=0.5, extra_trees=True,
                                    reg_lambda=5.0, subsample=0.8, subsample_freq=1, n_jobs=6, verbose=-1, random_state=sd).fit(X2[idx[tr]], y2[idx[tr]]).predict_proba(X2[idx[va]])[:, 1]
        oof2[idx[va]] = p / 3
m = ph[["pair_id", "hand_id"]].merge(sl[["pair_id", "hand_id"]].assign(c2=oof2), on=["pair_id", "hand_id"], how="left")
clf2 = np.where(m.c2.notna(), m.c2.fillna(0), -1e9 + s1)
print(f"(c) stage-2 classifier alone {ev(clf2)}  two+clf2 avg then blend et: {ev(0.5 * (0.5 * rn(two) + 0.5 * rn(clf2)) + 0.5 * rn(et))}  {time.time()-t:.0f}s", flush=True)
# (d) stage-2 fold-bagging: stage 2 trained on shortlists from different stage-1 fold splits (different seeds of GroupKFold order)
bag = []
for shuffle_seed in (0, 1, 2):
    order = np.random.RandomState(shuffle_seed).permutation(len(ph))   # permute rows -> GroupKFold assigns groups differently
    ph_p = ph.iloc[order].reset_index(drop=True); S.ph = ph_p
    _, two_p = stage2(s1[order], K=12, trunc=10); inv = np.empty_like(order); inv[order] = np.arange(len(order)); bag.append(two_p[inv])
S.ph = ph
two_bag = np.mean([rn(b) for b in bag], axis=0)
print(f"(d) stage-2 fold-bag(3) two {ev(two_bag)}  blend et: {ev(0.5 * two_bag + 0.5 * rn(et))}  {time.time()-t:.0f}s", flush=True)
