"""Why did the second stage give +0.0281 in the experiment but +0.0128 in the pipeline?

The pipeline trains the second stage on a shortlist built from a SINGLE-seed first
stage, but at inference the shortlist comes from the 3-seed average of the family
rankers. The shortlist the model was trained on is therefore not the shortlist it is
asked to re-rank. This script evaluates both first stages, paired, on the same folds,
and sweeps the shortlist size and truncation level.
"""
import sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import WORK, FAMILIES, N_JOBS, SEED
from evidence import map5_from_scores, CONS_PROPS, consensus
from ranker_ablate import load, cv, BASE

t = time.time()
ph, rel, F, RELF = load()
print(f"pair-hands {len(ph)}, evidence {int(ph.y.sum())}, features {len(F)}", flush=True)


def stage2(s1, K=20, trunc=5, cons=True, params=None, seeds=(SEED,)):
    """Re-rank the top-K of `s1` with pair-consensus features; return MAP@5."""
    d = ph.copy(); d["s1"] = s1
    d["rk1"] = d.groupby("pair_id").s1.rank(ascending=False, method="first")
    sl = d[d.rk1 <= K].copy()
    feats = list(F)
    if cons:
        C, CF = consensus(sl); sl = pd.concat([sl, C], axis=1); feats = feats + CF
    p = {**(params or BASE), "lambdarank_truncation_level": trunc}
    X = sl[feats].values.astype(np.float32); y = sl.y.values.astype(int); g = sl.pair_id.values
    oof = np.full(len(sl), np.nan)
    for f in FAMILIES:
        idx = np.where((sl.behavior_family == f).values)[0]
        for tr, va in GroupKFold(5).split(X[idx], y[idx], g[idx]):
            tri = idx[tr]; tri = tri[np.argsort(g[tri], kind="stable")]
            _, cnt = np.unique(g[tri], return_counts=True)
            acc = np.zeros(len(va))
            for sd in seeds:
                acc += lgb.LGBMRanker(**{**p, "random_state": sd}).fit(X[tri], y[tri], group=cnt).predict(X[idx[va]])
            oof[idx[va]] = acc / len(seeds)
    m = d.merge(sl[["pair_id", "hand_id"]].assign(s2=oof), on=["pair_id", "hand_id"], how="left")
    comb = np.where(m.s2.notna(), m.s2.fillna(0), -1e9 + m.s1)
    r = {"all": round(map5_from_scores(d, comb, rel), 4)}
    for f in FAMILIES:
        mk = (d.behavior_family == f).values
        r[f[:4]] = round(map5_from_scores(d[mk], comb[mk], rel), 4)
    # recall of the shortlist: an upper bound for any second stage
    r["recallK"] = round(sl.y.sum() / d.y.sum(), 4)
    return r, comb


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    s1 = {}
    for name, seeds in [("1seed", (SEED,)), ("3seed", (SEED, 7, 2024))]:
        r, o = cv(ph, rel, F, seeds=seeds)
        s1[name] = o
        print(f"stage1 {name:6s} {r}  {time.time()-t:.0f}s", flush=True)
    np.save(WORK / "stage1_oof_seeds.npy", np.vstack([s1["1seed"], s1["3seed"]]))
    for name in ("1seed", "3seed"):
        for K in (20,):
            r, _ = stage2(s1[name], K=K)
            print(f"stage2 on {name:6s} K={K:2d} trunc=5      {r}  {time.time()-t:.0f}s", flush=True)
    if which == "all":
        for K in (10, 15, 30, 50):
            r, _ = stage2(s1["3seed"], K=K)
            print(f"stage2 on 3seed  K={K:2d} trunc=5      {r}  {time.time()-t:.0f}s", flush=True)
        for trunc in (3, 10, 20):
            r, _ = stage2(s1["3seed"], trunc=trunc)
            print(f"stage2 on 3seed  K=20 trunc={trunc:<2d}     {r}  {time.time()-t:.0f}s", flush=True)
        r, _ = stage2(s1["3seed"], cons=False)
        print(f"stage2 on 3seed  K=20 NO consensus  {r}  {time.time()-t:.0f}s", flush=True)
        r, _ = stage2(s1["3seed"], seeds=(SEED, 7, 2024))
        print(f"stage2 on 3seed  K=20 3-seed stage2 {r}  {time.time()-t:.0f}s", flush=True)
