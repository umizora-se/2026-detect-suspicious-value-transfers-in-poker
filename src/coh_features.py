"""Pair features from the COHERENCE of a pair's most suspicious hands.

The planted evidence hands of a pair resemble each other (same seat distance, same
showdown pattern; this is what the second-stage evidence re-ranker exploits). A
pair that is merely noisy has high-scoring hands that share nothing. For each pair,
take the K hands with the highest general evidence-ranker score and measure how
alike they are (top-K std of each property, and the contrast of the top-K mean
against the pair's overall mean).

Leakage control mirrors hand_scores.py: development positive pairs use out-of-fold
scores. Output: work/coh_{phase}{suffix}.parquet with columns coh_*.
"""
import time, pickle, sys
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from evidence import FEATS, CONS_PROPS
from hand_pu import scan_phase
from hand_scores import PARAMS
from features import FRAC, SUFFIX

K = 10


def aggregate(df: pl.DataFrame) -> pl.DataFrame:
    top = lambda c: pl.col(c).sort_by("s_all", descending=True).head(K)
    aggs = [pl.len().alias("coh_n")]
    for c in CONS_PROPS:
        aggs += [top(c).std().alias(f"coh_{c}_tstd"),
                 ((top(c).mean() - pl.col(c).mean()) / (pl.col(c).std() + 1e-6)).alias(f"coh_{c}_contrast"),
                 (top(c).std() / (pl.col(c).std() + 1e-6)).alias(f"coh_{c}_stdratio")]
    out = df.group_by("pid_a", "pid_b").agg(aggs).sort("pid_a", "pid_b")
    ratio = [f"coh_{c}_stdratio" for c in CONS_PROPS]
    return out.with_columns(coh_index=pl.mean_horizontal([pl.col(r).fill_nan(None) for r in ratio]))


def score_oof_positive(pos, rel, model):
    """Out-of-fold general-ranker scores for the development positive pairs (small: ~45k rows)."""
    from evidence import load_pairhand
    ph = load_pairhand("development", pos).to_pandas().merge(pos[["pid_a", "pid_b", "pair_id"]], on=["pid_a", "pid_b"])
    Xp = ph[FEATS].values.astype(np.float32); yp = np.array([h in rel[p] for p, h in zip(ph.pair_id, ph.hand_id)]).astype(int)
    oof = np.zeros(len(ph), np.float32)
    for tr, va in GroupKFold(5).split(Xp, yp, ph.pair_id.values):
        oof[va] = lgb.LGBMClassifier(**PARAMS).fit(Xp[tr], yp[tr]).predict_proba(Xp[va])[:, 1]
    return pl.DataFrame({"pid_a": ph.pid_a.astype("uint32"), "pid_b": ph.pid_b.astype("uint32"), "hand_id": ph.hand_id, "s_oof": oof})


def main():
    t = time.time()
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    pos = lab[lab.label == 1]
    ev = pd.read_csv(DATA / "development_evidence.csv"); rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
    model = pickle.load(open(WORK / "evidence_models.pkl", "rb"))["all"]
    oof = score_oof_positive(pos, rel, model)
    print("positive-pair OOF rows", len(oof), f"{time.time()-t:.0f}s", flush=True)
    for phase in (["development"] if FRAC < 1.0 else ["development", "evaluation"]):
        parts = []
        for lo in range(0, 400, 50):   # pairs never span tables, so per-chunk aggregation is exact
            d = scan_phase(phase, lo, lo + 50).collect()
            s = model.predict_proba(d.select(FEATS).to_numpy().astype(np.float32))[:, 1].astype(np.float32)
            d = d.select(["pid_a", "pid_b", "hand_id"] + CONS_PROPS).with_columns(s_all=pl.Series(s))
            if phase == "development":
                d = d.join(oof, on=["pid_a", "pid_b", "hand_id"], how="left").with_columns(
                    s_all=pl.coalesce("s_oof", "s_all")).drop("s_oof")
            parts.append(aggregate(d))
            print(phase, lo, f"{time.time()-t:.0f}s", flush=True)
        out = pl.concat(parts).sort("pid_a", "pid_b")
        sfx = SUFFIX if phase == "development" else ""
        out.write_parquet(WORK / f"coh_{phase}{sfx}.parquet")
        print(phase, out.shape, f"{time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
