"""Untried pair-model methods: (e) feature selection by importance, (f) adversarial (dev vs eval) importance weighting."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import json, numpy as np, pandas as pd, polars as pl, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from experiments import run, PARAMS, df, y, X, fold, suspect, feats
from train_pair import fit_pu
from config import WORK, SEED
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
base, _ = run("ET2000 (v35)", pseudo_pos=True, params=ET)
# (e) importance from the full fit, then top-k subsets
w = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float); yy = y.copy(); s = suspect.values; yy[s] = 1
m = fit_pu(X, yy, w, ET); imp = pd.Series(m.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
for k in (150, 250, 350):
    keep = [feats.index(f) for f in imp.index[:k]]
    Xk = X[:, keep]
    import experiments as E; Xfull = E.X; E.X = Xk
    run(f"(e) top-{k} features by gain", pseudo_pos=True, params=ET); E.X = Xfull
# (f) adversarial validation: dev candidates vs evaluation pairs on the same features -> weight dev rows by p(eval)/(1-p(eval))
ev = pl.read_parquet(WORK / "pairs_evaluation.parquet").to_pandas()
for fn in ("handscore_evaluation.parquet", "handpu_evaluation.parquet"):
    ev = ev.merge(pl.read_parquet(WORK / fn).to_pandas(), on=["pid_a", "pid_b"], how="left")
Xe = ev[feats].values.astype(np.float32)
Xa = np.vstack([X, Xe]); ya = np.r_[np.zeros(len(X)), np.ones(len(Xe))]
adv = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, colsample_bytree=0.5, subsample=0.5, subsample_freq=1, n_jobs=6, verbose=-1, random_state=SEED)
from sklearn.model_selection import StratifiedKFold
p = np.zeros(len(Xa))
for a, b in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xa, ya):
    p[b] = adv.fit(Xa[a], ya[a]).predict_proba(Xa[b])[:, 1]
print(f"(f) adversarial AUC dev-vs-eval: {roc_auc_score(ya, p):.4f}", flush=True)
imp_adv = pd.Series(adv.feature_importances_, index=feats).sort_values(ascending=False); print("   top shift features:", imp_adv.head(8).index.tolist(), flush=True)
pe = p[:len(X)]; iw = np.clip(pe / (1 - pe + 1e-6), 0.1, 10); iw = iw / iw.mean()
import experiments as E
def run_w(name, wmul):
    oof = np.zeros(len(df))
    for k in range(5):
        tr = fold != k; ytr = y.copy()
        ww = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float)
        pw = (ww[(y == 0) & tr].sum() / y[tr].sum()) ** 0.5; ww = np.where(y == 1, pw, ww); ytr[s] = 1; ww[s] = 0.5 * pw
        ww = ww * wmul
        oof[fold == k] = fit_pu(X[tr], ytr[tr], ww[tr], ET).predict_proba(X[fold == k])[:, 1]
    clean = ~s
    print(f"{name:34s} AP_all {average_precision_score(y, oof):.4f}  AP_clean {average_precision_score(y[clean], oof[clean]):.4f}", flush=True)
run_w("(f) importance-weighted (p/(1-p))", iw)
run_w("(f) sqrt importance weights", np.sqrt(iw) / np.sqrt(iw).mean())
# eval-like weighting only on negatives (keep positives at full weight)
iw2 = np.where(y == 1, 1.0, iw); run_w("(f) weights on negatives only", iw2)
