"""Item 2: can pair-level signals flag positives of an UNSEEN family? Leave one family out of every model; on held-out
positives vs seen positives (both scored out-of-fold) measure AUC of: global risk, OvR-max, OvR/global ratio, family
classifier max-prob, and a typicality score (k-NN distance to the seen positives in standardised feature space)."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from config import WORK, FAMILIES, SEED
from train_pair import load_dev, make_folds, fit_pu, PARAMS
L = {**PARAMS, "num_leaves": 15, "n_estimators": 1000, "extra_trees": True}
df = load_dev(); df["fold"] = make_folds(df); feats = json.load(open(WORK / "feats.json"))
X = df[feats].values.astype(np.float32); fold = df.fold.values; grp = df.grp.values; fam = df.behavior_family.values
oo = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]
sus = (df[["pid_a", "pid_b"]].merge(oo, on=["pid_a", "pid_b"], how="left").oof_risk.fillna(0).values > 0.3) & (grp == "unlabeled")
pos = grp == "pos"
def weights(ymask):
    w = np.where(ymask, 1.0, np.where(grp == "hardneg", 1.0, 0.3)).astype(float); pw = (w[~ymask].sum() / max(ymask.sum(), 1)) ** 0.5
    return np.where(ymask, pw, w)
for held in FAMILIES:
    seen = [f for f in FAMILIES if f != held]; drop = pos & (fam == held)      # never in training
    ypos = pos & ~drop
    glob = np.zeros(len(df)); ovr = np.zeros((3, len(df))); fmax = np.zeros(len(df))
    for k in range(5):
        tr = (fold != k) & ~drop; te = fold == k
        y = ypos.astype(int).copy(); w = weights(ypos); y[sus & tr] = 1; w[sus & tr] = 0.5 * w[ypos].mean()
        glob[te] = fit_pu(X[tr], y[tr], w[tr], L).predict_proba(X[te])[:, 1]
        for i, f in enumerate(seen):
            yf = (ypos & (fam == f)).astype(int); wf = weights(ypos & (fam == f)); wf[ypos & (fam != f)] = 0; wf[sus] = 0
            keep = tr & (wf > 0); ovr[i, te] = fit_pu(X[keep], yf[keep], wf[keep], L).predict_proba(X[te])[:, 1]
        ptr = tr & ypos
        fm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=10, colsample_bytree=0.6, n_jobs=6, verbose=-1, random_state=SEED).fit(X[ptr], fam[ptr])
        fmax[te] = fm.predict_proba(X[te]).max(1)
    omax = ovr[:2].max(0)
    # typicality: distance to the 10 nearest seen positives (standardised on positives), computed for positives only
    P = X[pos]; mu, sd = P.mean(0), P.std(0) + 1e-6; Z = (X - mu) / sd
    nn = NearestNeighbors(n_neighbors=11).fit(Z[ypos]); dist = nn.kneighbors(Z[pos])[0]
    # seen positives include themselves at distance 0 -> drop the first column; held-out do not, so drop the last
    d_typ = np.where(drop[pos], dist[:, :10].mean(1), dist[:, 1:11].mean(1))
    lab = drop[pos].astype(int)      # 1 = unseen family
    sig = {"global risk (low=unseen)": -glob[pos], "OvR max (low=unseen)": -omax[pos], "OvR/global ratio (low)": -(omax[pos] / (glob[pos] + 1e-6)),
           "family max-prob (low)": -fmax[pos], "typicality distance (high)": d_typ}
    line = f"held-out {held:22s}: " + "  ".join(f"{k} AUC {roc_auc_score(lab, v):.3f}" for k, v in sig.items())
    print(line, flush=True)
    hi = glob[pos] > 0.5
    print(f"   among positives with global risk > 0.5 (n={int(hi.sum())}, unseen {int((lab[hi]==1).sum())}): typicality AUC {roc_auc_score(lab[hi], d_typ[hi]):.3f}  ratio AUC {roc_auc_score(lab[hi], -(omax[pos][hi] / (glob[pos][hi] + 1e-6))):.3f}", flush=True)
