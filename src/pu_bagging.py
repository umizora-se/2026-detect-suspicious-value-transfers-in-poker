"""PU bagging (Mordelet & Vert 2014): many classifiers positives vs random unlabeled subsamples; unlabeled scored out-of-bag."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score
from experiments import run, PARAMS, df, y, X, fold, suspect
from config import SEED
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
base, _ = run("ET2000 (v35 config)", pseudo_pos=True, params=ET)
clean = ~suspect.values; hard = (df.grp == "hardneg").values; unl = (df.grp == "unlabeled").values; pos = y == 1
rng = np.random.RandomState(SEED)
def bag(n_bags=30, k_unl=3000, params=None, w_hard=1.0):
    scores = np.zeros(len(df)); counts = np.zeros(len(df))
    for b in range(n_bags):
        ui = rng.choice(np.where(unl)[0], k_unl, replace=False); tr = np.concatenate([np.where(pos | hard)[0], ui])
        yy = pos[tr].astype(int); ww = np.where(pos[tr], 1.0, np.where(hard[tr], w_hard, 1.0)); ww = np.where(yy == 1, ww * (ww[yy == 0].sum() / max(yy.sum(), 1)) ** 0.5, ww)
        m = lgb.LGBMClassifier(**{**(params or ET), "random_state": SEED + b}).fit(X[tr], yy, sample_weight=ww)
        oob = np.ones(len(df), bool); oob[tr] = False           # positives/hard negatives are in every bag -> scored in-sample (like the labelled rows)
        s = m.predict_proba(X)[:, 1]; scores[oob] += s[oob]; counts[oob] += 1
        scores[~oob] += s[~oob] * 0.0    # in-bag rows: handled below via fold CV
    return scores / np.maximum(counts, 1)
# unlabeled rows: out-of-bag; positives/hard negatives need out-of-fold treatment -> run bagging within the 5 folds for those
def bag_cv(n_bags=20, k_unl=3000, params=None):
    out = np.zeros(len(df))
    for k in range(5):
        tr_f = fold != k; te = fold == k
        pos_tr = np.where(pos & tr_f)[0]; hard_tr = np.where(hard & tr_f)[0]; unl_all = np.where(unl)[0]
        sc = np.zeros(len(df)); ct = np.zeros(len(df))
        for b in range(n_bags):
            ui = rng.choice(unl_all[tr_f[unl_all]], k_unl, replace=False); tr = np.concatenate([pos_tr, hard_tr, ui])
            yy = pos[tr].astype(int); ww = np.ones(len(tr)); ww = np.where(yy == 1, ww * (ww[yy == 0].sum() / max(yy.sum(), 1)) ** 0.5, ww)
            m = lgb.LGBMClassifier(**{**(params or ET), "n_estimators": 600, "random_state": SEED + b}).fit(X[tr], yy, sample_weight=ww)
            s = m.predict_proba(X[te])[:, 1]; sc[te] += s; ct[te] += 1
        out[te] = sc[te] / ct[te]
    return out
oof_b = bag_cv()
rn = lambda v: pd.Series(v).rank(pct=True).values
def rep(name, s):
    print(f"{name:34s} AP_all {average_precision_score(y, s):.4f}  AP_clean {average_precision_score(y[clean], s[clean]):.4f}", flush=True)
rep("PU bagging (20 bags x 3000 unl)", oof_b); rep("rank-avg(base, PU bagging)", 0.5 * rn(base) + 0.5 * rn(oof_b)); rep("rank-avg .7/.3", 0.7 * rn(base) + 0.3 * rn(oof_b))
np.save("../work/pu_bag_oof.npy", oof_b)
