"""The evidence ranker treats every non-listed hand of a positive pair as a negative, but the
labels are capped at five per pair, so genuinely manipulated hands sit in the negative class.
Three ways of handling them, judged by MAP@5 against the true planted hands.
"""
import numpy as np, pandas as pd, lightgbm as lgb, time
from sklearn.model_selection import GroupKFold
from config import FAMILIES, N_JOBS, SEED
from evidence import map5_from_scores
from ranker_ablate import load, BASE

ph, rel, F, RELF = load()
y = ph.y.values.astype(int); grp = ph.pair_id.values; X = ph[F].values.astype(np.float32)
spu = ph.s_pu.values
amb = (y == 0) & (spu > np.quantile(spu, 0.0))     # placeholder, set per threshold below


def run(name, mode="base", thr=None, gain=0.3, params=BASE):
    t = time.time(); oof = np.zeros(len(ph))
    lab = y.copy()
    if mode != "base":
        a = (y == 0) & (spu > thr)
        if mode == "partial":
            lab = np.where(y == 1, 2, np.where(a, 1, 0))
    for f in FAMILIES:
        idx = np.where((ph.behavior_family == f).values)[0]
        for tr, va in GroupKFold(5).split(X[idx], y[idx], grp[idx]):
            tri = idx[tr]
            if mode == "mask":
                tri = tri[~((y[tri] == 0) & (spu[tri] > thr))]
            tri = tri[np.argsort(grp[tri], kind="stable")]
            _, cnt = np.unique(grp[tri], return_counts=True)
            p = dict(params)
            if mode == "partial":
                p["label_gain"] = [0, gain, 1.0]
            m = lgb.LGBMRanker(**p).fit(X[tri], lab[tri], group=cnt)
            oof[idx[va]] = m.predict(X[idx[va]])
    r = {"all": round(map5_from_scores(ph, oof, rel), 4)}
    for f in FAMILIES:
        mk = ph.behavior_family == f
        r[f[:4]] = round(map5_from_scores(ph[mk], oof[mk], rel), 4)
    n_amb = int(((y == 0) & (spu > thr)).sum()) if thr else 0
    print(f"{name:38s} {r}  ambiguous={n_amb:6d}  {time.time()-t:.0f}s", flush=True)
    return oof


if __name__ == "__main__":
    print(f"pair-hands {len(ph)}, planted evidence {int(y.sum())}, s_pu on non-evidence: "
          f"q90={np.quantile(spu[y==0],0.9):.3f} q99={np.quantile(spu[y==0],0.99):.3f}, on evidence median={np.median(spu[y==1]):.3f}")
    run("base (all non-listed are negative)")
    for q in [0.99, 0.97, 0.95]:
        thr = float(np.quantile(spu[y == 0], q))
        run(f"mask top {(1-q)*100:.0f}% by hand-PU", "mask", thr)
    for q, g in [(0.99, 0.3), (0.97, 0.3), (0.97, 0.6)]:
        thr = float(np.quantile(spu[y == 0], q))
        run(f"partial label top {(1-q)*100:.0f}% gain {g}", "partial", thr, g)
