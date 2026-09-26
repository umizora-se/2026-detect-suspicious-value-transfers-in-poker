"""Re-run the evidence-ranker decisions that were taken on the non-deterministic pipeline.

Every configuration is evaluated with the same folds, the same feature frame and the
same inputs, so the differences are paired and reproducible. Reports MAP@5 overall and
per family.
"""
import time
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from evidence import load_pairhand, FEATS, map5_from_scores

BASE = dict(objective="lambdarank", lambdarank_truncation_level=10, label_gain=[0, 1], n_estimators=500,
            learning_rate=0.03, num_leaves=15, min_child_samples=40, colsample_bytree=0.7, reg_lambda=5.0,
            n_jobs=N_JOBS, verbose=-1, random_state=SEED)
REL_COLS = ["transfer", "pot_bb", "contrib_sum", "v_n", "v_call", "o_fold", "aggr_sum", "n_act",
            "hu_pot_start", "v_tocall", "aggr_amt", "max_amt", "pol_vs_partner", "pol_surprise"]


def load():
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    pos = lab[lab.label == 1]
    ev = pd.read_csv(DATA / "development_evidence.csv"); rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
    ph = load_pairhand("development", pos).to_pandas().merge(pos[["pid_a", "pid_b", "pair_id", "behavior_family"]], on=["pid_a", "pid_b"])
    ph["y"] = [h in rel[p] for p, h in zip(ph.pair_id, ph.hand_id)]
    for fn, keys, drop in [("handpu_train_oof.parquet", ["pair_id", "hand_id"], ["pid_a", "pid_b"]),
                           ("handseq_dev_hands.parquet", ["pid_a", "pid_b", "hand_id"], []),
                           ("seq_evidence_dev_oof.parquet", ["pair_id", "hand_id"], ["behavior_family", "y"])]:
        if (WORK / fn).exists():
            ph = ph.merge(pd.read_parquet(WORK / fn).drop(columns=drop, errors="ignore"), on=keys, how="left")
    sc = [c for c in ["s_pu", "s_pu_coor", "s_pu_dire", "s_pu_soft", "s_seq", "s_seq_coor", "s_seq_dire", "s_seq_soft", "s_gru"] if c in ph]
    ph[sc] = ph[sc].fillna(0.0)
    g = ph.groupby("pair_id")
    for c in REL_COLS:
        if c in ph:
            ph[c + "_rk"] = g[c].rank(pct=True)
            ph[c + "_z"] = (ph[c] - g[c].transform("mean")) / (g[c].transform("std") + 1e-6)
    return ph, rel, FEATS + sc, [c + s for c in REL_COLS if c in ph for s in ("_rk", "_z")]


def cv(ph, rel, feats, params=BASE, per_family=True, seeds=(SEED,)):
    X = ph[feats].values.astype(np.float32); y = ph.y.values.astype(int); grp = ph.pair_id.values
    oof = np.zeros(len(ph))
    groups = FAMILIES if per_family else ["all"]
    for f in groups:
        mk = np.ones(len(ph), bool) if f == "all" else (ph.behavior_family == f).values
        idx = np.where(mk)[0]
        for tr, va in GroupKFold(5).split(X[idx], y[idx], grp[idx]):
            tri = idx[tr]; tri = tri[np.argsort(grp[tri], kind="stable")]
            _, cnt = np.unique(grp[tri], return_counts=True)
            p = np.zeros(len(va))
            for sd in seeds:
                p += lgb.LGBMRanker(**{**params, "random_state": sd}).fit(X[tri], y[tri], group=cnt).predict(X[idx[va]])
            oof[idx[va]] = p / len(seeds)
    r = {"all": map5_from_scores(ph, oof, rel)}
    for f in FAMILIES:
        mk = ph.behavior_family == f
        r[f[:4]] = map5_from_scores(ph[mk], oof[mk], rel)
    return {k: round(v, 4) for k, v in r.items()}, oof


if __name__ == "__main__":
    t = time.time()
    ph, rel, F, RELF = load()
    print(f"pair-hands {len(ph)}, evidence {int(ph.y.sum())}, base features {len(F)}, relative {len(RELF)}", flush=True)
    base, oof_b = cv(ph, rel, F)
    print(f"{'base (family-specific, trunc 10)':42s}", base, f"{time.time()-t:.0f}s", flush=True)
    for name, kw in [("truncation 5", dict(params={**BASE, "lambdarank_truncation_level": 5})),
                     ("truncation 20", dict(params={**BASE, "lambdarank_truncation_level": 20})),
                     ("3 seeds averaged", dict(seeds=(SEED, 7, 2024))),
                     ("num_leaves 31", dict(params={**BASE, "num_leaves": 31, "min_child_samples": 20})),
                     ("1000 trees lr 0.015", dict(params={**BASE, "n_estimators": 1000, "learning_rate": 0.015}))]:
        r, _ = cv(ph, rel, F, **kw)
        print(f"{name:42s}", r, f"{time.time()-t:.0f}s", flush=True)
    r, _ = cv(ph, rel, F + RELF)
    print(f"{'+ within-pair relative features':42s}", r, f"{time.time()-t:.0f}s", flush=True)
    gen, oof_g = cv(ph, rel, F, per_family=False)
    print(f"{'general ranker (no family split)':42s}", gen, f"{time.time()-t:.0f}s", flush=True)
    g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
    for w in [0.2, 0.3, 0.5]:
        s = (1 - w) * rn(oof_b) + w * rn(oof_g)
        print(f"{'blend general w=' + str(w):42s}", {"all": round(map5_from_scores(ph, s, rel), 4)}, flush=True)
    np.save(WORK / "ranker_ablate_oof.npy", np.vstack([oof_b, oof_g]))
