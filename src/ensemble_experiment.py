"""Model-diversity ensemble on the development candidate set (same folds/weights as experiments.py):
LightGBM (pseudo-pos + leaves15) vs CatBoost vs their rank average."""
import sys, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from catboost import CatBoostClassifier
from config import WORK, FAMILIES, N_JOBS, SEED
from train_pair import load_dev, make_folds, fit_pu, PARAMS

df = load_dev(); df["fold"] = make_folds(df)
feats = json.load(open(WORK / "feats.json"))
v4 = pd.read_parquet(WORK / "dev_oof_v4.parquet")[["pid_a", "pid_b", "oof_risk"]]
df = df.merge(v4, on=["pid_a", "pid_b"], how="left")
suspect = ((df.grp == "unlabeled") & (df.oof_risk > 0.3)).values
y0 = (df.grp == "pos").astype(int).values
X = df[feats].values.astype(np.float32); fold = df.fold.values
L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}


def targets():
    y = y0.copy()
    w = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float)
    pw = (w[y == 0].sum() / y.sum()) ** 0.5
    w = np.where(y == 1, pw, w); y[suspect] = 1; w[suspect] = 0.5 * pw
    return y, w


def report(name, s):
    clean = ~suspect; lab = (df.grp != "unlabeled").values; order = np.argsort(-s)
    res = dict(AP_all=average_precision_score(y0, s), AP_clean=average_precision_score(y0[clean], s[clean]),
               AP_hardneg=average_precision_score(y0[lab], s[lab]), top300=int(y0[order[:300]].sum()), top500=int(y0[order[:500]].sum()))
    for f in FAMILIES:
        mk = clean & (((df.behavior_family == f) | (y0 == 0)).values); res["AP_" + f[:4]] = average_precision_score(y0[mk], s[mk])
    print(f"{name:26s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)


y, w = targets()
oof_l = np.zeros(len(df)); oof_c = np.zeros(len(df))
for k in range(5):
    t = time.time(); tr = fold != k
    m = fit_pu(X[tr], y[tr], w[tr], L15); oof_l[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    cb = CatBoostClassifier(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=5, rsm=0.5, random_seed=SEED, thread_count=N_JOBS, verbose=0)
    cb.fit(X[tr], y[tr], sample_weight=w[tr]); oof_c[fold == k] = cb.predict_proba(X[fold == k])[:, 1]
    print(f"fold {k} {time.time()-t:.0f}s", flush=True)
report("lightgbm", oof_l); report("catboost", oof_c)
rn = lambda v: pd.Series(v).rank(pct=True).values
for wc in [0.3, 0.5]:
    report(f"rank-avg lgb/cb w_cb={wc}", (1 - wc) * rn(oof_l) + wc * rn(oof_c))
report("mean prob lgb/cb", 0.5 * oof_l + 0.5 * oof_c)
np.save(WORK / "oof_catboost.npy", oof_c)
