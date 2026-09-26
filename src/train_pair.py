"""Step 2/3/5: pair risk model (PU learning) + behaviour family classifier.

Validation = 5-fold over ALL development candidate pairs (positives, confirmed
non-targets and unlabelled pairs). Every pair gets an out-of-fold score, so the
reported AP is computed against the realistic negative pool.
"""
import sys, time, json, os
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from metrics import behavior_map

ID_COLS = ["pid_a", "pid_b", "shared", "tid", "big_bb"]
SEAT_ONLY = ["log_shared", "gross", "net_flow", "imb", "max_t", "transfer_p90", "big_transfer_rate", "both_vpip_r", "both_sd_r",
             "one_fold_r", "gap_bb_r", "wl_max", "wl_min", "pot_when_both"]

PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.6, reg_lambda=5.0, n_jobs=N_JOBS, verbose=-1, random_state=SEED)


def load_dev(use_handscore=True):
    pairs = pl.read_parquet(WORK / "pairs_development.parquet").to_pandas()
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    assert (lab.pid_a < lab.pid_b).all()
    df = pairs.merge(lab[["pid_a", "pid_b", "pair_id", "label", "behavior_family"]], on=["pid_a", "pid_b"], how="left")
    df["grp"] = np.where(df.label == 1, "pos", np.where(df.label == 0, "hardneg", "unlabeled"))
    df["behavior_family"] = df.behavior_family.fillna("none")
    if use_handscore:
        hs = pl.read_parquet(WORK / "handscore_development.parquet").to_pandas()
        df = df.merge(hs, on=["pid_a", "pid_b"], how="left")
        if (WORK / "handpu_development.parquet").exists() and not os.environ.get("NO_HANDPU"):
            df = df.merge(pl.read_parquet(WORK / "handpu_development.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if (WORK / "cond_development.parquet").exists() and not os.environ.get("NO_COND"):
            df = df.merge(pl.read_parquet(WORK / "cond_development.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if (WORK / "ct_development.parquet").exists() and not os.environ.get("NO_CT"):   # collusion-table features (AAAI-13)
            df = df.merge(pl.read_parquet(WORK / "ct_development.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if (WORK / "meta_development.parquet").exists() and not os.environ.get("NO_META"):
            df = df.merge(pl.read_parquet(WORK / "meta_development.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if (WORK / "handseq_development.parquet").exists() and not os.environ.get("NO_HANDSEQ"):
            df = df.merge(pl.read_parquet(WORK / "handseq_development.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
    print(df.grp.value_counts().to_dict(), "labelled pairs missing from candidates:", len(lab) - df.pair_id.notna().sum())
    return df


def make_folds(df, n=5):
    fold = np.zeros(len(df), dtype=int)
    strat = df.grp.astype(str) + "_" + df.behavior_family.astype(str)
    for i, (_, va) in enumerate(StratifiedKFold(n, shuffle=True, random_state=SEED).split(df, strat)):
        fold[va] = i
    return fold


def fit_pu(X, y, w, params=PARAMS):
    return lgb.LGBMClassifier(**params).fit(X, y, sample_weight=w)


def cv_risk(df, feats, unl_weight=0.3, pos_weight=None, params=PARAMS, tag=""):
    fold = df["fold"].values
    y = (df.grp == "pos").astype(int).values
    w = np.where(df.grp == "pos", 1.0, np.where(df.grp == "hardneg", 1.0, unl_weight))
    if pos_weight is None:
        pos_weight = (w[y == 0].sum() / y.sum()) ** 0.5   # partial rebalancing
    w = np.where(y == 1, pos_weight, w)
    X = df[feats].values.astype(np.float32)
    oof = np.zeros(len(df))
    imps = np.zeros(len(feats))
    for k in range(5):
        tr, va = fold != k, fold == k
        m = fit_pu(X[tr], y[tr], w[tr], params)
        oof[va] = m.predict_proba(X[va])[:, 1]
        imps += m.feature_importances_
    report(df, oof, tag)
    return oof, pd.Series(imps, index=feats).sort_values(ascending=False)


def report(df, oof, tag=""):
    y = (df.grp == "pos").astype(int).values
    lab = df.grp != "unlabeled"
    res = {"AP_all": average_precision_score(y, oof), "AUC_all": roc_auc_score(y, oof),
           "AP_vs_hardneg": average_precision_score(y[lab], oof[lab])}
    for f in FAMILIES:
        mk = (df.behavior_family == f) | (y == 0)
        res["AP_" + f[:4]] = average_precision_score(y[mk], oof[mk])
    order = np.argsort(-oof)
    res["pos_in_top300"] = int(y[order[:300]].sum()); res["pos_in_top1000"] = int(y[order[:1000]].sum())
    print(tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, flush=True)
    return res


def cv_family(df, feats, oof_risk):
    """Multiclass family model trained on positives; predicted for every pair."""
    pos = df.grp == "pos"
    X = df[feats].values.astype(np.float32)
    yfam = df.behavior_family.map({f: i for i, f in enumerate(FAMILIES)})
    pred = np.zeros((len(df), 3))
    fold = df["fold"].values
    for k in range(5):
        tr = pos.values & (fold != k)
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=10, colsample_bytree=0.6,
                               n_jobs=N_JOBS, verbose=-1, random_state=SEED).fit(X[tr], yfam[tr].astype(int))
        pred[fold == k] = m.predict_proba(X[fold == k])
    fam = np.array(FAMILIES)[pred.argmax(1)]
    acc = (fam[pos] == df.behavior_family[pos]).mean()
    print(f"family accuracy on positives (OOF): {acc:.4f}")
    print(pd.crosstab(df.behavior_family[pos], fam[pos]))
    bm = behavior_map(df.behavior_family.values, fam, oof_risk)
    print(f"BehaviorMAP (dev candidates, predicted family for all pairs): {bm:.4f}")
    return fam, pred


def main():
    t = time.time()
    df = load_dev()
    df["fold"] = make_folds(df)
    feats = [c for c in df.columns if c not in ID_COLS + ["pair_id", "label", "behavior_family", "grp", "fold"]]
    print(len(feats), "features")
    oof_seat, _ = cv_risk(df, SEAT_ONLY, tag="[seat-only]")
    oof, imp = cv_risk(df, feats, tag="[all feats]")
    print(imp.head(30))
    fam, fam_proba = cv_family(df, feats, oof)
    df["oof_risk"] = oof; df["oof_family"] = fam
    for i, f in enumerate(FAMILIES):
        df["p_" + f] = fam_proba[:, i]
    df[ID_COLS + ["pair_id", "label", "behavior_family", "grp", "fold", "oof_risk", "oof_family"] + ["p_" + f for f in FAMILIES]].to_parquet(WORK / "dev_oof.parquet")
    json.dump(feats, open(WORK / "feats.json", "w"))
    print("done", time.time() - t)


if __name__ == "__main__":
    main()
