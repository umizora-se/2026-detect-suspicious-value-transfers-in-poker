"""Per-player post-processing of pair risk scores.

A colluding player almost always has exactly one partner, so for each player we
compare every pair's risk with that player's best pair and shrink the others.
Variants:
  mult  : risk * alpha ** (# of the two players for whom this pair is not their top pair)
  ratio : risk * (risk / max_risk_of_player) ** beta, using the weaker of the two players
"""
import sys, json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from config import WORK, FAMILIES


def player_max(df, col):
    a = df[["pid_a", col]].rename(columns={"pid_a": "pid"})
    b = df[["pid_b", col]].rename(columns={"pid_b": "pid"})
    return pd.concat([a, b]).groupby("pid")[col].max()


def apply(df, col="risk", mode="mult", alpha=0.5, beta=1.0):
    pm = player_max(df, col)
    ma = df.pid_a.map(pm).values; mb = df.pid_b.map(pm).values
    r = df[col].values
    if mode == "mult":
        k = (r < ma - 1e-12).astype(int) + (r < mb - 1e-12).astype(int)
        return r * alpha ** k
    if mode == "ratio":
        rel = np.minimum(r / np.maximum(ma, 1e-9), r / np.maximum(mb, 1e-9))
        return r * rel ** beta
    raise ValueError(mode)


def evaluate(df, s, susp):
    y = (df.grp == "pos").astype(int).values
    clean = ~susp
    order = np.argsort(-s)
    res = dict(AP_all=average_precision_score(y, s), AP_clean=average_precision_score(y[clean], s[clean]),
               top300=int(y[order[:300]].sum()), top500=int(y[order[:500]].sum()))
    for f in FAMILIES:
        mk = clean & (((df.behavior_family == f) | (y == 0)).values)
        res["AP_" + f[:4]] = average_precision_score(y[mk], s[mk])
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}


def main():
    d = pd.read_parquet(WORK / "dev_oof_v4.parquet")
    oof = np.load(WORK / "oof_experiments.npy")[0]   # pseudo-pos + leaves15, all features (AP_clean 0.8933)
    d["risk"] = oof
    susp = ((d.grp == "unlabeled") & (d.oof_risk > 0.3)).values
    print("base            ", evaluate(d, d.risk.values, susp))
    for a in [0.7, 0.5, 0.3, 0.15, 0.05]:
        print(f"mult alpha={a:<5}", evaluate(d, apply(d, mode="mult", alpha=a), susp))
    for b in [0.5, 1.0, 2.0]:
        print(f"ratio beta={b:<5}", evaluate(d, apply(d, mode="ratio", beta=b), susp))


if __name__ == "__main__":
    main()
