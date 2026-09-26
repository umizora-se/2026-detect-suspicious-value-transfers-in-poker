"""OvR family-model parameter search, evaluated on the shipped combination rank-avg(global, OvR max).
Global model fixed to the v35 configuration (extra_trees 2000)."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import time, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from experiments import run, PARAMS, df, y, X, fold, suspect
from train_pair import fit_pu
from config import FAMILIES
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
g, _ = run("global ET2000", pseudo_pos=True, params=ET)
rn = lambda v: pd.Series(v).rank(pct=True).values


def ovr(params, seeds=(42,)):
    stack = []
    for fam in FAMILIES:
        oof = np.zeros(len(df))
        for k in range(5):
            tr = fold != k
            ytr = ((df.grp == "pos") & (df.behavior_family == fam)).astype(int).values
            w = np.where(ytr == 1, 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float)
            w[((df.grp == "pos") & (df.behavior_family != fam)).values] = 0.0; w[suspect.values] = 0.0
            pw = (w[(ytr == 0) & tr].sum() / max(ytr[tr].sum(), 1)) ** 0.5; w = np.where(ytr == 1, pw, w)
            keep = tr & (w > 0)
            for sd in seeds:
                oof[fold == k] += fit_pu(X[keep], ytr[keep], w[keep], {**params, "random_state": sd}).predict_proba(X[fold == k])[:, 1] / len(seeds)
        stack.append(oof)
    return np.vstack(stack).max(0)


L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
V = {"OvR L15 (pre-v35 shipped)": L15, "OvR ET2000 (v35 shipped)": ET,
     "OvR ET1000": {**ET, "n_estimators": 1000}, "OvR ET leaves7 x3000": {**ET, "num_leaves": 7, "n_estimators": 3000},
     "OvR ET minchild15": {**ET, "min_child_samples": 15}, "OvR ET colsample0.4": {**ET, "colsample_bytree": 0.4},
     "OvR ET lambda20": {**ET, "reg_lambda": 20.0}}
for name, p in V.items():
    t = time.time(); m = ovr(p)
    s = 0.5 * rn(g) + 0.5 * rn(m)
    print(f"{name:30s} OvR-max AP_all {average_precision_score(y, m):.4f}   rank-avg(global, OvR) AP_all {average_precision_score(y, s):.4f}   {time.time()-t:.0f}s", flush=True)
for wgt in (0.3, 0.7):
    m = ovr(ET); s = (1 - wgt) * rn(g) + wgt * rn(m)
    print(f"{'blend weight OvR=' + str(wgt):30s} rank-avg AP_all {average_precision_score(y, s):.4f}", flush=True)
