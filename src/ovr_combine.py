"""How to combine the global model with the OvR family models: evaluated on AP_clean / AP_hardneg (AP_all penalises
catching hidden positives among the unlabelled) and on where the 19 missed positives end up."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from experiments import run, PARAMS, df, y, suspect
from train_pair import fit_pu
from config import FAMILIES
from experiments import X, fold
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
rn = lambda v: pd.Series(v).rank(pct=True).values
g, _ = run("global ET2000", pseudo_pos=True, params=ET)


def ovr(params):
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
            oof[fold == k] = fit_pu(X[keep], ytr[keep], w[keep], params).predict_proba(X[fold == k])[:, 1]
        stack.append(oof)
    return np.vstack(stack).max(0)


m = ovr(ET)
clean = ~suspect.values; lab = (df.grp != "unlabeled").values
missed = ((df.grp == "pos") & (pd.Series(g).values < 0.1)).values
def rep(name, s):
    r = pd.Series(s).rank(ascending=False).values
    print(f"{name:32s} AP_all {average_precision_score(y, s):.4f}  AP_clean {average_precision_score(y[clean], s[clean]):.4f}  "
          f"AP_hardneg {average_precision_score(y[lab], s[lab]):.4f}  missed-19 median rank {np.median(r[missed]):7.0f}  n(missed in top1000) {int((r[missed] <= 1000).sum())}", flush=True)
rep("global only", g)
rep("OvR max only", m)
for w in (0.3, 0.5, 0.7):
    rep(f"rank-avg w_ovr={w}", (1 - w) * rn(g) + w * rn(m))
rep("max(rank_g, rank_ovr)", np.maximum(rn(g), rn(m)))
rep("noisy-or of probs", 1 - (1 - g) * (1 - m))
rep("rank-avg then max w/ ovr top", np.where(rn(m) > 0.999, np.maximum(rn(g), rn(m)), 0.5 * rn(g) + 0.5 * rn(m)))
print("global-only rank of the missed 19:", np.sort(pd.Series(g).rank(ascending=False).values[missed]).astype(int)[:19])
print("OvR-max   rank of the missed 19:", np.sort(pd.Series(m).rank(ascending=False).values[missed]).astype(int)[:19])
