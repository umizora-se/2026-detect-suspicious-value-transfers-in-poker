"""Leave-one-family-out: how well does each scoring scheme rank positives of a
family it has never been trained on?

The evaluation set contains `other_coordination`, a mechanism absent from every
public label. The pair risk we submit is a rank average of a global model and
the maximum of three one-vs-rest family models. If the OvR part collapses on an
unseen family, that average is the wrong bet — exactly the asymmetry found for
the evidence rankers. Holding out one disclosed family from all training
simulates the situation.
"""
import json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score
from config import WORK, FAMILIES, N_JOBS, SEED
from train_pair import load_dev, make_folds, fit_pu, PARAMS

L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
df = load_dev(); df["fold"] = make_folds(df)
feats = json.load(open(WORK / "feats.json"))
v4 = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]
df = df.merge(v4, on=["pid_a", "pid_b"], how="left")
suspect = ((df.grp == "unlabeled") & (df.oof_risk > 0.3)).values
y0 = (df.grp == "pos").astype(int).values
fam = df.behavior_family.values
X = df[feats].values.astype(np.float32); fold = df.fold.values
rn = lambda v: pd.Series(v).rank(pct=True).values


def weights(pos_mask):
    w = np.where(pos_mask, 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float)
    pw = (w[~pos_mask].sum() / max(pos_mask.sum(), 1)) ** 0.5
    return np.where(pos_mask, pw, w)


def oof_scores(pos_mask, drop_mask):
    """Out-of-fold scores of a binary model with `pos_mask` as positives; rows in
    `drop_mask` never appear in training (they are the held-out family)."""
    y = pos_mask.astype(int).copy(); w = weights(pos_mask); w = np.where(drop_mask, 0.0, w)
    y[suspect & ~drop_mask] = 1; w[suspect & ~drop_mask] = 0.5 * w[pos_mask].mean() if pos_mask.any() else 0.0
    oof = np.zeros(len(df))
    for k in range(5):
        tr = (fold != k) & (w > 0)
        m = fit_pu(X[tr], y[tr], w[tr], L15); oof[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    return oof


if __name__ == "__main__":
    print(f"{'held-out family':24s} {'global':>8} {'OvR max':>8} {'0.5/0.5':>8} {'0.7 glob':>9} {'seen (ref)':>11}")
    for held in FAMILIES:
        t = time.time()
        drop = (y0 == 1) & (fam == held)          # unseen family: never in any training set
        seen = [f for f in FAMILIES if f != held]
        g = oof_scores((y0 == 1) & (fam != held), drop)
        ovr = np.max(np.vstack([oof_scores((y0 == 1) & (fam == f), drop) for f in seen]), axis=0)
        # evaluate only on the held-out family's positives against the clean negative pool
        keep = drop | ((y0 == 0) & ~suspect)
        yy = drop[keep].astype(int)
        res = {}
        for name, s in [("global", g), ("ovr", ovr), ("blend50", 0.5 * rn(g) + 0.5 * rn(ovr)), ("blend70", 0.7 * rn(g) + 0.3 * rn(ovr))]:
            res[name] = average_precision_score(yy, s[keep])
        # reference: the same family when it IS in training
        gs = oof_scores(y0 == 1, np.zeros(len(df), bool))
        ref = average_precision_score(yy, gs[keep])
        print(f"{held:24s} {res['global']:8.4f} {res['ovr']:8.4f} {res['blend50']:8.4f} {res['blend70']:9.4f} {ref:11.4f}  {time.time()-t:.0f}s", flush=True)
