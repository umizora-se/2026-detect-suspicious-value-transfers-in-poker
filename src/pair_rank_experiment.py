"""Pair-level ranking objective and hard-negative weighting.

AP is decided by the ordering at the top, but the pair model is fitted with log
loss. This compares the current binary model with LambdaRank over the whole
candidate set, and with a heavier weight on the 1,488 confirmed non-targets
(the deliberately difficult negatives).
"""
import json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score
from config import WORK, FAMILIES, N_JOBS, SEED
from train_pair import load_dev, make_folds, fit_pu, PARAMS

df = load_dev(); df["fold"] = make_folds(df)
feats = json.load(open(WORK / "feats.json"))
v4 = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]
df = df.merge(v4, on=["pid_a", "pid_b"], how="left")
suspect = ((df.grp == "unlabeled") & (df.oof_risk > 0.3)).values
y0 = (df.grp == "pos").astype(int).values
X = df[feats].values.astype(np.float32); fold = df.fold.values
L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}


def targets(hardneg_w=1.0, unl_w=0.3, pseudo_w=0.5):
    y = y0.copy()
    w = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", hardneg_w, unl_w)).astype(float)
    pw = (w[y == 0].sum() / y.sum()) ** 0.5
    w = np.where(y == 1, pw, w); y[suspect] = 1; w[suspect] = pseudo_w * pw
    return y, w


def report(name, s, t0):
    clean = ~suspect; lab = (df.grp != "unlabeled").values; order = np.argsort(-s)
    res = dict(AP_all=average_precision_score(y0, s), AP_clean=average_precision_score(y0[clean], s[clean]),
               AP_hardneg=average_precision_score(y0[lab], s[lab]), top300=int(y0[order[:300]].sum()), top500=int(y0[order[:500]].sum()))
    for f in FAMILIES:
        mk = clean & (((df.behavior_family == f) | (y0 == 0)).values); res["AP_" + f[:4]] = average_precision_score(y0[mk], s[mk])
    print(f"{name:34s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, f"{time.time()-t0:.0f}s", flush=True)


def run_binary(name, params=L15, **kw):
    t0 = time.time(); y, w = targets(**kw); oof = np.zeros(len(df))
    for k in range(5):
        tr = fold != k
        m = fit_pu(X[tr], y[tr], w[tr], params); oof[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    report(name, oof, t0); return oof


def run_rank(name, trunc, params=None, **kw):
    t0 = time.time(); y, w = targets(**kw); oof = np.zeros(len(df))
    p = dict(objective="lambdarank", lambdarank_truncation_level=trunc, label_gain=[0, 1], n_estimators=1000,
             learning_rate=0.03, num_leaves=15, min_child_samples=30, colsample_bytree=0.6, reg_lambda=5.0,
             n_jobs=N_JOBS, verbose=-1, random_state=SEED)
    if params:
        p.update(params)
    tid = df.tid.values
    for k in range(5):
        tr = np.where(fold != k)[0]
        tr = tr[np.argsort(tid[tr], kind="stable")]          # one query per table (LightGBM caps a query at 10k rows)
        _, cnt = np.unique(tid[tr], return_counts=True)
        m = lgb.LGBMRanker(**p).fit(X[tr], y[tr], group=cnt, sample_weight=w[tr])
        oof[fold == k] = m.predict(X[fold == k])
    report(name, oof, t0); return oof


if __name__ == "__main__":
    base = run_binary("binary (current)")
    r300 = run_rank("lambdarank/table trunc 30", 30)
    r1000 = run_rank("lambdarank/table trunc 100", 100)
    rn = lambda v: pd.Series(v).rank(pct=True).values
    for w_ in [0.3, 0.5]:
        report(f"rank-avg binary/lambda w={w_}", (1 - w_) * rn(base) + w_ * rn(r1000), time.time())
