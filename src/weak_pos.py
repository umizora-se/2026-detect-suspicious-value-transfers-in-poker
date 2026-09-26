"""Item 3: add the pseudo-positive pairs' hands to stage-1 ranker training as weak groups (their current top-k as label 1).
Evaluated by GroupKFold over the TRUE positive pairs only (weak groups are always in the training folds)."""
import time, pickle, numpy as np, pandas as pd, polars as pl, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import WORK, DATA, FAMILIES, SEED
from ranker_ablate import load, BASE
from evidence import load_pairhand, map5_from_scores, FEATS
t = time.time(); ph, rel, F, RELF = load()
S3 = (SEED, 7, 2024)
# pseudo-positive pairs and their hands
oo = pd.read_parquet(WORK / "dev_oof_v26.parquet"); ps = oo[(oo.grp == "unlabeled") & (oo.oof_risk > 0.3)][["pid_a", "pid_b", "oof_family"]].copy()
ps["pair_id"] = ["PSEUDO%04d" % i for i in range(len(ps))]
pw = load_pairhand("development", ps).to_pandas().merge(ps[["pid_a", "pid_b", "pair_id", "oof_family"]], on=["pid_a", "pid_b"])
for fn, keys, drop in [("handpu_dev_hands.parquet", ["pid_a", "pid_b", "hand_id"], []), ("handseq_dev_hands.parquet", ["pid_a", "pid_b", "hand_id"], []), ("seq_evidence_dev_hands.parquet", ["pid_a", "pid_b", "hand_id"], [])]:
    if (WORK / fn).exists():
        ex = pd.read_parquet(WORK / fn).drop(columns=drop, errors="ignore"); pw = pw.merge(ex, on=keys, how="left")
sc = [c for c in F if c not in FEATS]; missing = [c for c in sc if c not in pw.columns]
for c in missing: pw[c] = 0.0
pw[sc] = pw[sc].fillna(0.0)
print("pseudo pairs", len(ps), "hands", len(pw), "score feats missing (zero-filled):", missing, f"{time.time()-t:.0f}s", flush=True)
# label their top-K hands with the shipped family rankers
rk = pickle.load(open(WORK / "evidence_rankers.pkl", "rb"))
Xw = pw[rk["feats"]].values.astype(np.float32); sw = np.zeros(len(pw))
for f in FAMILIES:
    mk = (pw.oof_family == f).values
    if mk.any(): sw[mk] = np.mean([m.predict(Xw[mk]) for m in rk["models"][f]], axis=0)
pw["s"] = sw; pw["rk"] = pw.groupby("pair_id").s.rank(ascending=False, method="first")
X = ph[F].values.astype(np.float32); y = ph.y.values.astype(int); grp = ph.pair_id.values; fam = ph.behavior_family.values
Xp = pw[F].values.astype(np.float32); gp = pw.pair_id.values; famp = pw.oof_family.values


def cv(params, K=5, wweight=0.3, seeds=S3):
    oof = np.zeros(len(ph))
    yp = (pw.rk <= K).astype(int).values if K > 0 else None
    for f in FAMILIES:
        idx = np.where(fam == f)[0]; pidx = np.where(famp == f)[0]
        for tr, va in GroupKFold(5).split(X[idx], y[idx], grp[idx]):
            tri = idx[tr]; tri = tri[np.argsort(grp[tri], kind="stable")]
            Xt, yt, gt, wt = X[tri], y[tri], grp[tri], np.ones(len(tri))
            if K > 0 and len(pidx):
                pp = pidx[np.argsort(gp[pidx], kind="stable")]
                Xt = np.vstack([Xt, Xp[pp]]); yt = np.concatenate([yt, yp[pp]]); gt = np.concatenate([gt, gp[pp]]); wt = np.concatenate([wt, np.full(len(pp), wweight)])
            _, cnt = np.unique(gt, return_counts=True)
            p = np.zeros(len(va))
            for sd in seeds:
                p += lgb.LGBMRanker(**{**params, "random_state": sd}).fit(Xt, yt, group=cnt, sample_weight=wt).predict(X[idx[va]])
            oof[idx[va]] = p / len(seeds)
    return oof


ET = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
for name, kw in {"base, no weak": dict(params=BASE, K=0), "base + weak K5 w0.3": dict(params=BASE, K=5, wweight=0.3),
                 "base + weak K5 w1.0": dict(params=BASE, K=5, wweight=1.0), "base + weak K3 w0.3": dict(params=BASE, K=3, wweight=0.3),
                 "ET, no weak": dict(params=ET, K=0), "ET + weak K5 w0.3": dict(params=ET, K=5, wweight=0.3)}.items():
    o = cv(**kw); print(f"{name:24s} MAP@5 {ev(o)}  {time.time()-t:.0f}s", flush=True)
    np.save(WORK / f"weak_{name.replace(' ', '_').replace(',', '').replace('.', '')}.npy", o)
