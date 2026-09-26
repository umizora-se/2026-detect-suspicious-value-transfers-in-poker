"""Multiple-instance features: score every (pair, hand) with the evidence
rankers (general + 3 family-specific) and aggregate per pair.

Leakage control: for development positive pairs the hand scores are
out-of-fold (GroupKFold by pair, per ranker); all other pairs are scored by
rankers fitted on all positives (they were never part of the training set).
Output: work/handscore_{phase}.parquet
"""
import glob, time, pickle
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from evidence import hand_features, FEATS
from features import subsample, FRAC, SUFFIX

RANKERS = ["all"] + FAMILIES
PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.7, reg_lambda=5.0, n_jobs=N_JOBS, verbose=-1, random_state=SEED)


def scan_phase(phase, tid_lo=None, tid_hi=None):
    lf = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == phase)
    if tid_lo is not None:
        lf = lf.filter((pl.col("tid") >= tid_lo) & (pl.col("tid") < tid_hi))
    lf = hand_features(subsample(lf))
    key = ["pid_a", "pid_b"]
    lf = lf.sort(key + ["started_at"]).with_columns(pos_frac=(pl.int_range(pl.len()).over(key) / pl.len().over(key)).cast(pl.Float32))
    return lf.select(key + ["hand_id"] + FEATS)


def aggregate(df: pl.DataFrame) -> pl.DataFrame:
    aggs = []
    for r in RANKERS:
        c = "s_" + r
        aggs += [pl.col(c).max().alias(f"hs_{r}_max"), pl.col(c).top_k(3).mean().alias(f"hs_{r}_top3"),
                 pl.col(c).top_k(5).mean().alias(f"hs_{r}_top5"), (pl.col(c) > 0.5).sum().alias(f"hs_{r}_n50"),
                 (pl.col(c) > 0.2).sum().alias(f"hs_{r}_n20"), pl.col(c).mean().alias(f"hs_{r}_mean"),
                 (pl.col(c) > 0.2).mean().alias(f"hs_{r}_r20")]
    return df.group_by("pid_a", "pid_b").agg(aggs).sort("pid_a", "pid_b")


def main():
    t = time.time()
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    pos = lab[lab.label == 1]
    ev = pd.read_csv(DATA / "development_evidence.csv"); rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
    models = pickle.load(open(WORK / "evidence_models.pkl", "rb"))

    # out-of-fold scores for the positive pairs' hands (45k rows: loaded on their own)
    keys = pl.DataFrame(pos[["pid_a", "pid_b"]]).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
    P = pl.concat([scan_phase("development", lo, lo + 50).join(keys.lazy(), on=["pid_a", "pid_b"], how="inner").collect()
                   for lo in range(0, 400, 50)])
    meta = pl.DataFrame(pos[["pid_a", "pid_b", "pair_id", "behavior_family"]]).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
    P = P.join(meta, on=["pid_a", "pid_b"], how="inner")
    Xp = P.select(FEATS).to_numpy().astype(np.float32)
    yp = np.array([h in rel[p] for p, h in zip(P["pair_id"], P["hand_id"])]).astype(int)
    grp = P["pair_id"].to_numpy(); fam = P["behavior_family"].to_numpy()
    oof_cols = {}
    for r in RANKERS:
        mk = np.ones(len(P), bool) if r == "all" else (fam == r)
        oof = models[r].predict_proba(Xp)[:, 1].astype(np.float32)
        sub_idx = np.where(mk)[0]
        for tr, va in GroupKFold(5).split(Xp[sub_idx], yp[sub_idx], grp[sub_idx]):
            m = lgb.LGBMClassifier(**PARAMS).fit(Xp[sub_idx[tr]], yp[sub_idx[tr]])
            oof[sub_idx[va]] = m.predict_proba(Xp[sub_idx[va]])[:, 1]
        oof_cols["s_" + r] = oof
    lookup = P.select("pid_a", "pid_b", "hand_id").with_columns([pl.Series(k + "_oof", v) for k, v in oof_cols.items()])
    del P, Xp
    print("positive-pair OOF done", lookup.height, f"{time.time()-t:.0f}s", flush=True)

    # both phases are scored in table-sized chunks; pairs never span tables, so the per-pair aggregates are exact
    for phase in ("development", "evaluation"):
        if phase == "evaluation" and FRAC < 1.0:
            break
        parts = []
        for lo in range(0, 400, 50):
            d = scan_phase(phase, lo, lo + 50).collect()
            if d.height == 0:
                continue
            X = d.select(FEATS).to_numpy().astype(np.float32)
            d = d.select("pid_a", "pid_b", "hand_id").with_columns([pl.Series("s_" + r, models[r].predict_proba(X)[:, 1].astype(np.float32)) for r in RANKERS])
            del X
            if phase == "development":
                d = d.join(lookup, on=["pid_a", "pid_b", "hand_id"], how="left")
                d = d.with_columns([pl.coalesce("s_" + r + "_oof", "s_" + r).alias("s_" + r) for r in RANKERS]).drop(["s_" + r + "_oof" for r in RANKERS])
            parts.append(aggregate(d)); del d
            print(f"  {phase} chunk {lo}-{lo + 50} {time.time()-t:.0f}s", flush=True)
        out = pl.concat(parts).sort("pid_a", "pid_b"); del parts
        sfx = SUFFIX if phase == "development" else ""
        out.write_parquet(WORK / f"handscore_{phase}{sfx}.parquet")
        print(phase, "aggregated", out.shape, f"{time.time()-t:.0f}s", flush=True)
        del out
    print("done", f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
