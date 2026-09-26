"""Does the model transfer to pairs with fewer shared hands (evaluation-like)?

Test bed: development pair features recomputed on a random 2/3 subset of hands
(pairs_development_sub1 / handscore_development_sub1). Models are trained on
held-in folds of the FULL features and scored on held-out folds of the
SUBSAMPLED features; variants add the subsampled rows to training.
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from config import WORK, FAMILIES, N_JOBS, SEED
from train_pair import load_dev, make_folds, fit_pu, PARAMS

L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
TRAIN_SUBS = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else []
TEST_SUBS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["_sub1"]
FEATSET = sys.argv[3] if len(sys.argv) > 3 else "all"
AUG_W = float(os.environ.get("AUG_W", "0.5"))
SUFFIX = TEST_SUBS[0]


def load_sub(df, suffix=None):
    suffix = SUFFIX if suffix is None else suffix
    sub = pl.read_parquet(WORK / f"pairs_development{suffix}.parquet").to_pandas()
    hs = pl.read_parquet(WORK / f"handscore_development{suffix}.parquet").to_pandas()
    sub = sub.merge(hs, on=["pid_a", "pid_b"], how="left")
    if (WORK / f"handpu_development{suffix}.parquet").exists():
        sub = sub.merge(pl.read_parquet(WORK / f"handpu_development{suffix}.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
    meta = df[["pid_a", "pid_b", "grp", "behavior_family", "fold", "susp"]]
    return meta.merge(sub, on=["pid_a", "pid_b"], how="inner")


def weights(d, unl_weight=0.3, pseudo_w=0.5):
    y = (d.grp == "pos").astype(int).values.copy()
    w = np.where(d.grp == "pos", 1.0, np.where(d.grp == "hardneg", 1.0, unl_weight)).astype(float)
    pos_weight = (w[y == 0].sum() / y.sum()) ** 0.5
    w = np.where(y == 1, pos_weight, w)
    s = d.susp.values
    y[s] = 1; w[s] = pseudo_w * pos_weight
    return y, w


def evaluate(name, d, oof):
    y = (d.grp == "pos").astype(int).values
    clean = ~d.susp.values
    order = np.argsort(-oof)
    res = dict(AP_all=average_precision_score(y, oof), AP_clean=average_precision_score(y[clean], oof[clean]),
               AUC=roc_auc_score(y, oof), top300=int(y[order[:300]].sum()), top500=int(y[order[:500]].sum()))
    for f in FAMILIES:
        mk = clean & (((d.behavior_family == f) | (y == 0)).values)
        res["AP_" + f[:4]] = average_precision_score(y[mk], oof[mk])
    print(f"{name:34s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)


def main():
    df = load_dev(); df["fold"] = make_folds(df)
    feats = json.load(open(WORK / "feats.json"))
    v4 = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]
    df = df.merge(v4, on=["pid_a", "pid_b"], how="left")
    df["susp"] = (df.grp == "unlabeled") & (df.oof_risk > 0.3)
    noshared = [f for f in feats if f != "log_shared" and not (f.startswith("hs_") and ("_n50" in f or "_n20" in f))]
    yf, wf = weights(df)
    fs_sel = feats if FEATSET == "all" else noshared
    trains = {sfx: load_sub(df, sfx) for sfx in TRAIN_SUBS}
    tests = {sfx: (trains[sfx] if sfx in trains else load_sub(df, sfx)) for sfx in TEST_SUBS}
    extra = list(trains.values()); ye_we = [weights(e) for e in extra]
    label = ("full+" + "+".join(t.strip("_") for t in TRAIN_SUBS) if TRAIN_SUBS else "full") + f" w={AUG_W}"
    configs = {f"train {label} [{FEATSET}] -> {t.strip('_')}": ("all", tests[t], fs_sel) for t in TEST_SUBS}
    configs[f"train {label} [{FEATSET}] -> full"] = ("all", None, fs_sel)
    for name, (train, test, fs) in configs.items():
        t = time.time()
        test_df = df if test is None else test
        oof = np.zeros(len(test_df))
        for k in range(5):
            if isinstance(train, str):
                trm_f = df.fold.values != k
                Xs = [df[fs].values[trm_f]]; Ys = [yf[trm_f]]; Ws = [wf[trm_f]]
                if train == "all":
                    for e, (ye, we) in zip(extra, ye_we):
                        m_ = e.fold.values != k
                        Xs.append(e[fs].values[m_]); Ys.append(ye[m_]); Ws.append(AUG_W * we[m_])
                X = np.vstack(Xs).astype(np.float32); y = np.concatenate(Ys); w = np.concatenate(Ws)
            else:
                trm = df.fold.values != k
                X = df[fs].values[trm].astype(np.float32); y = yf[trm]; w = wf[trm]
            m = fit_pu(X, y, w, L15)
            va = test_df.fold.values == k
            oof[va] = m.predict_proba(test_df[fs].values[va].astype(np.float32))[:, 1]
        evaluate(name, test_df, oof)


if __name__ == "__main__":
    main()
