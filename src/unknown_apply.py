"""How to USE the ratio: (1) threshold calibration on the leave-one-family-out simulation, (2) PairAP effect of a hybrid
risk (global rank instead of the OvR blend for low-ratio pairs) on held-out-family positives + clean negatives."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from config import WORK, FAMILIES, SEED
from train_pair import load_dev, make_folds, fit_pu, PARAMS
L = {**PARAMS, "num_leaves": 15, "n_estimators": 1000, "extra_trees": True}
df = load_dev(); df["fold"] = make_folds(df); feats = json.load(open(WORK / "feats.json"))
X = df[feats].values.astype(np.float32); fold = df.fold.values; grp = df.grp.values; fam = df.behavior_family.values
oo = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]
sus = (df[["pid_a", "pid_b"]].merge(oo, on=["pid_a", "pid_b"], how="left").oof_risk.fillna(0).values > 0.3) & (grp == "unlabeled")
pos = grp == "pos"; rn = lambda v: pd.Series(v).rank(pct=True).values
def weights(ymask):
    w = np.where(ymask, 1.0, np.where(grp == "hardneg", 1.0, 0.3)).astype(float); pw = (w[~ymask].sum() / max(ymask.sum(), 1)) ** 0.5
    return np.where(ymask, pw, w)
for held in FAMILIES:
    seen = [f for f in FAMILIES if f != held]; drop = pos & (fam == held); ypos = pos & ~drop
    glob = np.zeros(len(df)); ovr = np.zeros((2, len(df)))
    for k in range(5):
        tr = (fold != k) & ~drop; te = fold == k
        y = ypos.astype(int).copy(); w = weights(ypos); y[sus & tr] = 1; w[sus & tr] = 0.5 * w[ypos].mean()
        glob[te] = fit_pu(X[tr], y[tr], w[tr], L).predict_proba(X[te])[:, 1]
        for i, f in enumerate(seen):
            yf = (ypos & (fam == f)).astype(int); wf = weights(ypos & (fam == f)); wf[ypos & (fam != f)] = 0; wf[sus] = 0
            keep = tr & (wf > 0); ovr[i, te] = fit_pu(X[keep], yf[keep], wf[keep], L).predict_proba(X[te])[:, 1]
    omax = ovr.max(0); ratio = omax / (glob + 1e-6)
    hi = glob > 0.3
    q = lambda m: np.round(np.quantile(ratio[m], [0.05, 0.25, 0.5, 0.75, 0.95]), 3)
    print(f"held-out {held:22s} ratio quantiles | unseen pos: {q(drop)} | seen pos: {q(ypos)} | negatives(glob>0.3): {q(hi & ~pos)}", flush=True)
    # PairAP on held-out positives + clean negatives (exclude seen positives and suspects) for risk variants
    keep = drop | ((grp != "pos") & ~sus); yy = drop[keep].astype(int)
    blend = 0.5 * rn(glob) + 0.5 * rn(omax)
    for thr in (0.1, 0.2, 0.3, 0.5):
        low = ratio < thr
        hybrid = np.where(low, rn(glob), blend)
        print(f"   thr={thr}: flagged pos {int((low & drop).sum())}/{int(drop.sum())}, seen-pos flagged {int((low & ypos).sum())}/{int(ypos.sum())}, negatives(glob>0.3) flagged {int((low & hi & ~pos).sum())}/{int((hi & ~pos).sum())} | "
              f"AP unseen: blend {average_precision_score(yy, blend[keep]):.4f}  global {average_precision_score(yy, rn(glob)[keep]):.4f}  hybrid {average_precision_score(yy, hybrid[keep]):.4f}", flush=True)
    # and the seen families' AP under the hybrid (must not degrade)
    keep2 = ypos | ((grp != "pos") & ~sus); y2 = ypos[keep2].astype(int)
    print(f"   seen-family AP: blend {average_precision_score(y2, blend[keep2]):.4f}  hybrid(thr .2) {average_precision_score(y2, np.where(ratio < 0.2, rn(glob), blend)[keep2]):.4f}", flush=True)
