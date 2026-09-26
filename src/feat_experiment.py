"""Paired test of an extra per-pair feature file work/<prefix>_development.parquet in the shipped pair-model configuration.
usage: python3 feat_experiment.py <prefix>"""
import json, time, sys
import numpy as np, pandas as pd, polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from config import WORK, FAMILIES
from train_pair import load_dev, make_folds, fit_pu, PARAMS
L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
df = load_dev(); df["fold"] = make_folds(df)
PREFIX = sys.argv[1]
coh = pl.read_parquet(WORK / f"{PREFIX}_development.parquet").to_pandas()
df = df.merge(coh, on=["pid_a", "pid_b"], how="left")
feats = json.load(open(WORK / "feats.json"))
COH = [c for c in coh.columns if c.startswith(PREFIX + "_")]
v = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]
df = df.merge(v, on=["pid_a", "pid_b"], how="left")
suspect = ((df.grp == "unlabeled") & (df.oof_risk > 0.3)).values
y = (df.grp == "pos").astype(int).values; fold = df.fold.values


def run(name, fs):
    t = time.time(); X = df[fs].values.astype(np.float32); oof = np.zeros(len(df))
    for k in range(5):
        tr = fold != k; ytr = y.copy()
        w = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, 0.3))
        pw = (w[(y == 0) & tr].sum() / y[tr].sum()) ** 0.5; w = np.where(y == 1, pw, w).astype(float)
        ytr[suspect] = 1; w[suspect] = 0.5 * pw
        m = fit_pu(X[tr], ytr[tr], w[tr], L15); oof[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    res = {"AP_all": average_precision_score(y, oof)}
    for f in FAMILIES:
        mk = ((df.behavior_family == f) | (y == 0)).values & ~suspect
        res["AP_" + f[:4]] = average_precision_score(y[mk], oof[mk])
    order = np.argsort(-oof); res["top500"] = int(y[order[:500]].sum())
    print(f"{name:26s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, f"{time.time()-t:.0f}s", flush=True)
    return oof, pd.Series(m.feature_importances_, index=fs)


if __name__ == "__main__":
    print(PREFIX, "feats", len(COH), "null rate", round(float(df[COH].isna().any(axis=1).mean()), 4))
    for c in COH:
        pos = df.grp == "pos"; print(f"   {c:20s} pos mean {df.loc[pos, c].mean():9.4f}  other mean {df.loc[~pos, c].mean():9.4f}")
    base_oof, _ = run("base (shipped)", feats)
    oof, imp = run(f"+ {PREFIX} (all)", feats + COH)
    print(imp[COH].sort_values(ascending=False).head(12))
    for c in COH:
        print(f"   {c:20s} AUC alone {roc_auc_score(y, df[c].fillna(0)):.4f}")
