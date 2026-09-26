"""Evidence ranker variants: binary vs LambdaRank, within-pair relative features, capacity."""
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from evidence import load_pairhand, FEATS, map5_from_scores

REL_COLS = ["transfer", "pot_bb", "contrib_sum", "v_n", "v_call", "o_fold", "aggr_sum", "n_act", "hu_pot_start", "v_tocall", "aggr_amt", "max_amt"]


def add_relative(ph):
    g = ph.groupby("pair_id")
    for c in REL_COLS:
        ph[c + "_rk"] = g[c].rank(pct=True)
        ph[c + "_z"] = (ph[c] - g[c].transform("mean")) / (g[c].transform("std") + 1e-6)
    return ph, [c + "_rk" for c in REL_COLS] + [c + "_z" for c in REL_COLS]


def cv(ph, feats, rel, params, objective="binary", per_family=True):
    X = ph[feats].values.astype(np.float32); y = ph.y.values.astype(int); grp = ph.pair_id.values
    oof = np.zeros(len(ph))
    fams = FAMILIES if per_family else ["all"]
    for f in fams:
        mk = np.ones(len(ph), bool) if f == "all" else (ph.behavior_family == f).values
        idx = np.where(mk)[0]
        for tr, va in GroupKFold(5).split(X[idx], y[idx], grp[idx]):
            tri, vai = idx[tr], idx[va]
            if objective == "binary":
                m = lgb.LGBMClassifier(**params).fit(X[tri], y[tri]); oof[vai] = m.predict_proba(X[vai])[:, 1]
            else:
                order = np.argsort(grp[tri], kind="stable"); tri = tri[order]
                _, counts = np.unique(grp[tri], return_counts=True)
                # np.unique sorts groups; rows are sorted by grp so counts align
                m = lgb.LGBMRanker(**params).fit(X[tri], y[tri], group=counts); oof[vai] = m.predict(X[vai])
    res = {"all": map5_from_scores(ph, oof, rel)}
    for f in FAMILIES:
        mk = ph.behavior_family == f
        res[f[:4]] = map5_from_scores(ph[mk], oof[mk], rel)
    return {k: round(v, 4) for k, v in res.items()}, oof


def main():
    t = time.time()
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    pos = lab[lab.label == 1]
    ev = pd.read_csv(DATA / "development_evidence.csv"); rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
    ph = load_pairhand("development", pos).to_pandas().merge(pos[["pid_a", "pid_b", "pair_id", "behavior_family"]], on=["pid_a", "pid_b"])
    ph["y"] = [h in rel[p] for p, h in zip(ph.pair_id, ph.hand_id)]
    ph, relf = add_relative(ph)
    base = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=5.0, n_jobs=N_JOBS, verbose=-1, random_state=SEED)
    print("binary, family-specific (current)   ", cv(ph, FEATS, rel, base)[0], flush=True)
    print("binary + relative feats             ", cv(ph, FEATS + relf, rel, base)[0], flush=True)
    print("binary + relative, 1000 trees lr.02 ", cv(ph, FEATS + relf, rel, {**base, "n_estimators": 1000, "learning_rate": 0.02})[0], flush=True)
    print("binary + relative, leaves 31        ", cv(ph, FEATS + relf, rel, {**base, "num_leaves": 31, "min_child_samples": 20})[0], flush=True)
    rk = {**base, "objective": "lambdarank", "lambdarank_truncation_level": 10, "label_gain": [0, 1]}
    rk.pop("subsample", None)
    print("lambdarank + relative               ", cv(ph, FEATS + relf, rel, rk, objective="rank")[0], flush=True)
    print("lambdarank + relative, 1000 trees   ", cv(ph, FEATS + relf, rel, {**rk, "n_estimators": 1000, "learning_rate": 0.02}, objective="rank")[0], flush=True)
    print("done", f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
