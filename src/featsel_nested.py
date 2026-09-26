"""Nested feature selection: importance from the TRAINING folds only, top-k refit, evaluated out-of-fold. Paired with the base."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from experiments import PARAMS, df, y, X, fold, suspect, feats
from train_pair import fit_pu
from config import WORK, SEED
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
s = suspect.values; clean = ~s
def weights(tr):
    ww = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float)
    pw = (ww[(y == 0) & tr].sum() / y[tr].sum()) ** 0.5; ww = np.where(y == 1, pw, ww); ytr = y.copy(); ytr[s] = 1; ww[s] = 0.5 * pw
    return ytr, ww
res = {k: np.zeros(len(df)) for k in (0, 100, 150, 200)}
sel_all = {}
for k_fold in range(5):
    tr = fold != k_fold; te = fold == k_fold; ytr, ww = weights(tr)
    m0 = fit_pu(X[tr], ytr[tr], ww[tr], ET); res[0][te] = m0.predict_proba(X[te])[:, 1]
    imp = pd.Series(m0.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    for k in (100, 150, 200):
        keep = [feats.index(f) for f in imp.index[:k]]; sel_all.setdefault(k, []).append(set(imp.index[:k]))
        res[k][te] = fit_pu(X[tr][:, keep], ytr[tr], ww[tr], ET).predict_proba(X[te][:, keep])[:, 1]
    print(f"fold {k_fold} done", flush=True)
for k, oof in res.items():
    print(f"nested top-{k if k else 'all'}: AP_all {average_precision_score(y, oof):.4f}  AP_clean {average_precision_score(y[clean], oof[clean]):.4f}", flush=True)
for k, sets in sel_all.items():
    common = set.intersection(*sets); print(f"top-{k}: features common to all 5 folds: {len(common)}")
# a stable selection for deployment: features in the top-150 of at least 4 folds
from collections import Counter
cnt = Counter(f for sset in sel_all[150] for f in sset); stable = [f for f, c in cnt.items() if c >= 4]
json.dump(stable, open(WORK / "feats_top150_stable.json", "w")); print("stable top-150 (>=4 folds):", len(stable))
