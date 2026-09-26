"""Does the MIL score still add on top of the SHIPPED risk recipe (global extra_trees 2000 + OvR, rank-averaged)?"""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from experiments import run, PARAMS, df, y, X, fold, suspect
from train_pair import fit_pu
from config import FAMILIES, WORK
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}; rn = lambda v: pd.Series(v).rank(pct=True).values
g, _ = run("global ET2000", pseudo_pos=True, params=ET)
stack = []
for fam in FAMILIES:
    oof = np.zeros(len(df))
    for k in range(5):
        tr = fold != k; ytr = ((df.grp == "pos") & (df.behavior_family == fam)).astype(int).values
        w = np.where(ytr == 1, 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float); w[((df.grp == "pos") & (df.behavior_family != fam)).values] = 0.0; w[suspect.values] = 0.0
        pw = (w[(ytr == 0) & tr].sum() / max(ytr[tr].sum(), 1)) ** 0.5; w = np.where(ytr == 1, pw, w); keep = tr & (w > 0)
        oof[fold == k] = fit_pu(X[keep], ytr[keep], w[keep], ET).predict_proba(X[fold == k])[:, 1]
    stack.append(oof)
shipped = 0.5 * rn(g) + 0.5 * rn(np.vstack(stack).max(0)); np.save(WORK / "shipped_like_oof.npy", shipped)
# align the MIL scores (row order of dev_oof.parquet) to experiments.df
ref = pd.read_parquet(WORK / "dev_oof.parquet")[["pid_a", "pid_b"]]; mil = np.load(WORK / "mil2_oof.npy")
m = df[["pid_a", "pid_b"]].merge(ref.assign(mA=mil[0], mB=mil[1]), on=["pid_a", "pid_b"], how="left"); assert m.mA.notna().all()
clean = ~suspect.values; lab = (df.grp != "unlabeled").values
def rep(name, s): print(f"{name:34s} AP_all {average_precision_score(y, s):.4f}  AP_clean {average_precision_score(y[clean], s[clean]):.4f}  AP_hardneg {average_precision_score(y[lab], s[lab]):.4f}", flush=True)
rep("shipped-like (global ET + OvR)", shipped)
for k in ("mA", "mB"):
    for w_ in (0.1, 0.15, 0.2, 0.3): rep(f"  + MIL {k} w={w_}", (1 - w_) * rn(shipped) + w_ * rn(m[k].values))
pos = y == 1; r_s = pd.Series(shipped).rank(ascending=False).values
for w_ in (0.15,):
    r_b = pd.Series((1 - w_) * rn(shipped) + w_ * rn(m.mA.values)).rank(ascending=False).values
    print(f"positives ranked worse than 500: shipped {int((r_s[pos] > 500).sum())} -> blend {int((r_b[pos] > 500).sum())};  worse than 1000: {int((r_s[pos] > 1000).sum())} -> {int((r_b[pos] > 1000).sum())}")
