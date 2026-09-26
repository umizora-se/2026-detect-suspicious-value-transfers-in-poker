"""Evaluation-like shift: how much PairAP do we lose on shorter sessions, and does training on eval-like copies fix it?
Train variants -> tested on the 0.66-subsample (sub1) and the 0.5-subsample (sub2) copies of the development pairs."""
import sys, json, numpy as np, pandas as pd, polars as pl
from sklearn.metrics import average_precision_score
from config import WORK, FAMILIES
from train_pair import load_dev, make_folds, fit_pu, PARAMS
from shift_experiment import load_sub, weights
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
df = load_dev(); df["fold"] = make_folds(df); feats = json.load(open(WORK / "feats.json"))
v = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]; df = df.merge(v, on=["pid_a", "pid_b"], how="left"); df["susp"] = (df.grp == "unlabeled") & (df.oof_risk > 0.3)
subs = {s: load_sub(df, s) for s in ("_sub1", "_sub2", "_sub3")}
noshared = [f for f in feats if f != "log_shared" and not (f.startswith("hs_") and ("_n50" in f or "_n20" in f)) and not (f.startswith("hpu_") and "_n80" in f)]
def evaluate(name, cfg_train, fs, tests=("_sub1", "_sub2")):
    out = {}
    for t in tests + ("full",):
        test_df = df if t == "full" else subs[t]; oof = np.zeros(len(test_df))
        for k in range(5):
            Xs, Ys, Ws = [], [], []
            for src, w in cfg_train:
                e = df if src == "full" else subs[src]; ye, we = weights(e); m_ = e.fold.values != k
                Xs.append(e[fs].values[m_]); Ys.append(ye[m_]); Ws.append(w * we[m_])
            m = fit_pu(np.vstack(Xs).astype(np.float32), np.concatenate(Ys), np.concatenate(Ws), ET)
            va = test_df.fold.values == k; oof[va] = m.predict_proba(test_df[fs].values[va].astype(np.float32))[:, 1]
        y = (test_df.grp == "pos").astype(int).values; clean = ~test_df.susp.values
        out[t] = (round(average_precision_score(y, oof), 4), round(average_precision_score(y[clean], oof[clean]), 4))
    print(f"{name:40s} " + "  ".join(f"{t}: AP_all {a} AP_clean {c}" for t, (a, c) in out.items()), flush=True)
evaluate("shipped: full + 3 subs (w .5)", [("full", 1.0), ("_sub1", .5), ("_sub2", .5), ("_sub3", .5)], feats)
evaluate("full only", [("full", 1.0)], feats)
evaluate("subs only (3 copies)", [("_sub1", 1.0), ("_sub2", 1.0), ("_sub3", 1.0)], feats)
evaluate("full + 3 subs (w 1.0)", [("full", 1.0), ("_sub1", 1.0), ("_sub2", 1.0), ("_sub3", 1.0)], feats)
evaluate("shipped, no shared-dependent feats", [("full", 1.0), ("_sub1", .5), ("_sub2", .5), ("_sub3", .5)], noshared)
evaluate("subs only, no shared feats", [("_sub1", 1.0), ("_sub2", 1.0), ("_sub3", 1.0)], noshared)
