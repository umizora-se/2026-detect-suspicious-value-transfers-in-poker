"""GPU XGBoost as (a) pair-model member vs the shipped extra_trees LightGBM, (b) evidence stage-1 ranker member."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import time, numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from experiments import run, PARAMS, df, y, X, fold, suspect
from config import FAMILIES, SEED, WORK
t = time.time()
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
g_lgb, _ = run("LGB ET2000 (v35)", pseudo_pos=True, params=ET)


def run_xgb(name, params):
    oof = np.zeros(len(df))
    for k in range(5):
        tr = fold != k; ytr = y.copy()
        w = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float)
        pw = (w[(y == 0) & tr].sum() / y[tr].sum()) ** 0.5; w = np.where(y == 1, pw, w)
        s = suspect.values; ytr[s] = 1; w[s] = 0.5 * pw
        m = xgb.XGBClassifier(**params).fit(X[tr], ytr[tr], sample_weight=w[tr]); oof[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    clean = ~suspect.values
    print(f"{name:36s} AP_all {average_precision_score(y, oof):.4f}  AP_clean {average_precision_score(y[clean], oof[clean]):.4f}  corr(LGB) {pd.Series(oof).rank().corr(pd.Series(g_lgb).rank()):.3f}  {time.time()-t:.0f}s", flush=True)
    return oof


base = dict(device="cuda", tree_method="hist", n_jobs=4, random_state=SEED, verbosity=0)
V = {"XGB lossguide l15 2000 lr0.03": {**base, "n_estimators": 2000, "learning_rate": 0.03, "max_leaves": 15, "grow_policy": "lossguide", "max_depth": 0, "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 30, "reg_lambda": 5.0},
     "XGB depth6 2000 lr0.03": {**base, "n_estimators": 2000, "learning_rate": 0.03, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 30, "reg_lambda": 5.0},
     "XGB depth4 3000 lr0.03 bynode0.5": {**base, "n_estimators": 3000, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "colsample_bynode": 0.5, "min_child_weight": 30, "reg_lambda": 5.0}}
oofs = {}
for name, p in V.items():
    oofs[name] = run_xgb(name, p)
rn = lambda v: pd.Series(v).rank(pct=True).values
for name, o in oofs.items():
    print(f"  rank-avg(LGB, {name[:22]}): AP_all {average_precision_score(y, 0.5 * rn(g_lgb) + 0.5 * rn(o)):.4f}", flush=True)
np.save(WORK / "xgb_pair_oofs.npy", np.vstack([oofs[k] for k in oofs]))

# ---- (b) evidence ranker member
from ranker_ablate import load
from evidence import map5_from_scores
from stage2_experiment import stage2
ph, rel, F, RELF = load()
Xr = ph[F].values.astype(np.float32); yr = ph.y.values.astype(int); grp = ph.pair_id.values
def cv_xgb(params, seeds=(SEED, 7, 2024)):
    oof = np.zeros(len(ph))
    for f in FAMILIES:
        idx = np.where((ph.behavior_family == f).values)[0]
        for tr, va in GroupKFold(5).split(Xr[idx], yr[idx], grp[idx]):
            tri = idx[tr]; tri = tri[np.argsort(grp[tri], kind="stable")]
            qid = pd.factorize(grp[tri])[0]
            p = np.zeros(len(va))
            for sd in seeds:
                m = xgb.XGBRanker(**{**params, "random_state": sd}).fit(Xr[tri], yr[tri], qid=qid); p += m.predict(Xr[idx[va]])
            oof[idx[va]] = p / len(seeds)
    return oof
rb = dict(device="cuda", tree_method="hist", n_jobs=4, verbosity=0, objective="rank:ndcg", lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=10,
          n_estimators=500, learning_rate=0.03, max_leaves=15, grow_policy="lossguide", max_depth=0, min_child_weight=40, colsample_bytree=0.7, reg_lambda=5.0)
s1_base = np.load(WORK / "stage1_oof_seeds.npy")[1]; et = np.load(WORK / "ranker_best_oof.npy"); _, two = stage2(s1_base, K=12, trunc=10)
g = ph.pair_id.values; rnp = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
print("shipped blend (two/et):", ev(0.5 * rnp(two) + 0.5 * rnp(et)), flush=True)
for name, p in {"XGB rank:ndcg topk": rb, "XGB rank:ndcg mean": {**rb, "lambdarank_pair_method": "mean"}, "XGB rank:pairwise": {**rb, "objective": "rank:pairwise"},
                "XGB rank:ndcg bynode0.5": {**rb, "colsample_bynode": 0.5}}.items():
    o = cv_xgb(p); print(f"{name:28s} alone {ev(o)}  blend(two/et/xgb .4/.3/.3) {ev(0.4 * rnp(two) + 0.3 * rnp(et) + 0.3 * rnp(o))}  {time.time()-t:.0f}s", flush=True)
    np.save(WORK / f"xgb_rank_{name.split()[1].replace(':', '_')}_{len(name)}.npy", o)
