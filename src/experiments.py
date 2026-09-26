"""PU second stage + hyper-parameter comparison on the development candidate set.

'clean' AP excludes unlabelled pairs that the v1 model already scored > 0.5
(probable hidden positives) from the evaluation pool, so that different
training schemes are compared on the same, less contaminated pool.
"""
import sys, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from config import WORK, FAMILIES, N_JOBS, SEED
from train_pair import load_dev, make_folds, fit_pu, PARAMS, ID_COLS

df = load_dev()
df["fold"] = make_folds(df)
feats = json.load(open(WORK / "feats.json"))
SUSP_FILE = sys.argv[2] if len(sys.argv) > 2 else "dev_oof_v1.parquet"
SUSP_THR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
v1 = pd.read_parquet(WORK / SUSP_FILE)[["pid_a", "pid_b", "oof_risk"]]
df = df.merge(v1, on=["pid_a", "pid_b"], how="left")
suspect = (df.grp == "unlabeled") & (df.oof_risk > SUSP_THR)
print("suspected hidden positives (unlabelled, v1 oof>0.5):", int(suspect.sum()))
y = (df.grp == "pos").astype(int).values
X = df[feats].values.astype(np.float32)
fold = df.fold.values


def run(name, unl_weight=0.3, pos_pow=0.5, params=PARAMS, drop_suspect=False, pseudo_pos=False, pseudo_w=0.5, thr=0.5):
    t = time.time()
    oof = np.zeros(len(df))
    for k in range(5):
        tr = fold != k
        ytr = y.copy()
        w = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, unl_weight))
        pos_weight = (w[(y == 0) & tr].sum() / (y[tr].sum())) ** pos_pow
        w = np.where(y == 1, pos_weight, w).astype(float)
        if drop_suspect or pseudo_pos:
            # suspects determined from the CURRENT oof of a base model would leak; use v1 oof (already out-of-fold)
            s = suspect.values
            if drop_suspect:
                w[s] = 0.0
            if pseudo_pos:
                ytr[s] = 1; w[s] = pseudo_w * pos_weight
        keep = tr & (w > 0)
        m = fit_pu(X[keep], ytr[keep], w[keep], params)
        oof[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    clean = ~suspect.values
    lab = (df.grp != "unlabeled").values
    order = np.argsort(-oof)
    res = dict(AP_all=average_precision_score(y, oof), AP_clean=average_precision_score(y[clean], oof[clean]),
               AP_hardneg=average_precision_score(y[lab], oof[lab]), AUC_clean=roc_auc_score(y[clean], oof[clean]),
               top300=int(y[order[:300]].sum()), top500=int(y[order[:500]].sum()))
    for f in FAMILIES:
        mk = clean & (((df.behavior_family == f) | (y == 0)).values)
        res["AP_" + f[:4]] = average_precision_score(y[mk], oof[mk])
    print(f"{name:28s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, f"{time.time()-t:.0f}s", flush=True)
    return oof, res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = {}
    L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
    if which == "all":
        results["base"] = run("base (v1)")
        results["unl_w1"] = run("unl_weight=1.0", unl_weight=1.0)
        results["unl_w0.1"] = run("unl_weight=0.1", unl_weight=0.1)
        results["drop_suspect"] = run("drop suspects", drop_suspect=True)
        results["pseudo_pos"] = run("pseudo-positive suspects", pseudo_pos=True)
        results["leaves15"] = run("num_leaves=15, 1000 trees", params=L15)
        results["leaves63"] = run("num_leaves=63", params={**PARAMS, "num_leaves": 63, "min_child_samples": 50})
        results["pos_pow1"] = run("full rebalancing", pos_pow=1.0)
        results["pos_pow0"] = run("no rebalancing", pos_pow=0.0)
        results["drop+leaves15"] = run("drop suspects + leaves15", drop_suspect=True, params=L15)
    elif which == "noshared":
        drop = ["log_shared"] + [f for f in feats if f.startswith("hs_") and ("_n50" in f or "_n20" in f)]
        keep = [f for f in feats if f not in drop]
        print("dropping", len(drop), "features")
        results["pseudo+leaves15"] = run("pseudo-pos + leaves15 (all)", pseudo_pos=True, params=L15)
        X = df[keep].values.astype(np.float32); feats = keep
        results["noshared"] = run("pseudo-pos + leaves15 (no shared)", pseudo_pos=True, params=L15)
    elif which == "cap":
        base_oof, _ = run("pseudo+leaves15 (296 feats)", pseudo_pos=True, params=L15)
        # importance-based feature selection from a single full fit
        m = fit_pu(X, y, np.where(y == 1, 20.0, 1.0), L15)
        imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
        for k in [200, 150, 100]:
            keep = imp.index[:k].tolist(); Xk = df[keep].values.astype(np.float32)
            X_bak, f_bak = X, feats; X, feats = Xk, keep
            run(f"top-{k} features", pseudo_pos=True, params=L15)
            X, feats = X_bak, f_bak
        run("2000 trees lr 0.015", pseudo_pos=True, params={**L15, "n_estimators": 2000, "learning_rate": 0.015})
        run("extra_trees", pseudo_pos=True, params={**L15, "extra_trees": True})
        run("colsample 0.3", pseudo_pos=True, params={**L15, "colsample_bytree": 0.3})
        run("min_child 80, lambda 20", pseudo_pos=True, params={**L15, "min_child_samples": 80, "reg_lambda": 20.0})
    elif which == "ovr":
        # family-specific one-vs-rest risk models; combine by max or by average with the global model
        base_oof, base_res = run("pseudo-pos + leaves15 (global)", pseudo_pos=True, params=L15)
        fam_oofs = {}
        for fam in FAMILIES:
            t = time.time(); oof = np.zeros(len(df))
            for k in range(5):
                tr = fold != k
                ytr = ((df.grp == "pos") & (df.behavior_family == fam)).astype(int).values
                w = np.where(ytr == 1, 1.0, np.where(df.grp == "hardneg", 1.0, 0.3)).astype(float)
                # other-family positives are excluded (weight 0), suspects dropped from negatives
                w[((df.grp == "pos") & (df.behavior_family != fam)).values] = 0.0
                w[suspect.values] = 0.0
                pw = (w[(ytr == 0) & tr].sum() / max(ytr[tr].sum(), 1)) ** 0.5
                w = np.where(ytr == 1, pw, w)
                keep = tr & (w > 0)
                m = fit_pu(X[keep], ytr[keep], w[keep], L15); oof[fold == k] = m.predict_proba(X[fold == k])[:, 1]
            fam_oofs[fam] = oof
            yy = ((df.grp == "pos") & (df.behavior_family == fam)).astype(int).values
            mk = clean_mask = ~suspect.values
            print(f"  OvR {fam}: AP(own family, clean)={average_precision_score(yy[mk], oof[mk]):.4f} {time.time()-t:.0f}s", flush=True)
        stack = np.vstack([fam_oofs[f] for f in FAMILIES])
        def rep(name, s):
            clean = ~suspect.values; lab = (df.grp != "unlabeled").values; order = np.argsort(-s)
            res = dict(AP_all=average_precision_score(y, s), AP_clean=average_precision_score(y[clean], s[clean]),
                       AP_hardneg=average_precision_score(y[lab], s[lab]), top300=int(y[order[:300]].sum()), top500=int(y[order[:500]].sum()))
            for f in FAMILIES:
                mk = clean & (((df.behavior_family == f) | (y == 0)).values); res["AP_" + f[:4]] = average_precision_score(y[mk], s[mk])
            print(f"{name:28s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
        rep("OvR max", stack.max(0))
        rep("OvR sum (clipped)", np.clip(stack.sum(0), 0, 1))
        rep("0.5 global + 0.5 OvR max", 0.5 * base_oof + 0.5 * stack.max(0))
        rep("rank-avg global & OvR max", 0.5 * pd.Series(base_oof).rank(pct=True).values + 0.5 * pd.Series(stack.max(0)).rank(pct=True).values)
        np.save(WORK / "oof_ovr.npy", np.vstack([base_oof, stack]))
    elif which == "susp":
        results["pseudo+leaves15"] = run("pseudo-pos + leaves15", pseudo_pos=True, params=L15)
        results["pseudo_w1"] = run("pseudo-pos w=1.0 + leaves15", pseudo_pos=True, pseudo_w=1.0, params=L15)
        results["pseudo_w0.25"] = run("pseudo-pos w=0.25 + leaves15", pseudo_pos=True, pseudo_w=0.25, params=L15)
    else:
        results["base"] = run("base")
        results["pseudo+leaves15"] = run("pseudo-pos + leaves15", pseudo_pos=True, params=L15)
        hs = [f for f in feats if not f.startswith("hs_")]
        print("without handscore feats:", len(hs))
        X_full = X.copy(); feats_full = list(feats)
        X = df[hs].values.astype(np.float32); feats = hs
        results["no_hs_pseudo"] = run("no-handscore pseudo+leaves15", pseudo_pos=True, params=L15)
    pd.DataFrame({k: v[1] for k, v in results.items()}).T.to_csv(WORK / "experiments.csv")
    np.save(WORK / "oof_experiments.npy", np.vstack([v[0] for v in results.values()]))
