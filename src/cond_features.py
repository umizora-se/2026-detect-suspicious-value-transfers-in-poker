"""Conditional pair features: the ordinary pair aggregates recomputed on only the
K most suspicious hands of each pair (ranked by the hand-PU score).

Coordination is episodic, so averaging over all ~100 shared hands dilutes it.
The hand-score aggregates (hpu_*) already exploit this and gave the largest
single gain so far; this goes further by re-deriving the behavioural rates
themselves on the selected subset.

Selection uses s_pu, which is out-of-fold for the pairs the hand-PU model was
trained on and full-model elsewhere, so the leakage discipline matches hpu_*.

Output: work/cond_{phase}{suffix}.parquet with columns c{K}_*.
"""
import glob, time, os, sys
import numpy as np
import polars as pl
from config import WORK, MIN_SHARED
from features import subsample, FRAC, SUFFIX

KS = [10, 25]


def scan(phase):
    lf = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == phase)
    fn = "handpu_dev_hands.parquet" if phase == "development" else "handpu_eval_hands.parquet"
    sc = pl.scan_parquet(WORK / fn).select("pid_a", "pid_b", "hand_id", "s_pu").with_columns(
        pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
    return subsample(lf).join(sc, on=["pid_a", "pid_b", "hand_id"], how="inner")


def derive(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Per-hand quantities that the conditional aggregates are built from."""
    return lf.with_columns(
        transfer=pl.max_horizontal("t_ab", "t_ba"),
        v_call=pl.col("v_f_call_ab") + pl.col("v_f_call_ba"),
        v_fold=pl.col("v_f_fold_ab") + pl.col("v_f_fold_ba"),
        v_raise=pl.col("v_f_raise_ab") + pl.col("v_f_raise_ba"),
        v_allin=pl.col("v_f_allin_ab") + pl.col("v_f_allin_ba"),
        v_n=pl.col("v_n_ab") + pl.col("v_n_ba"),
        v_weak_call=pl.col("v_f_weak_call_ab") + pl.col("v_f_weak_call_ba"),
        v_strong_fold=pl.col("v_f_strong_fold_ab") + pl.col("v_f_strong_fold_ba"),
        v_raise_multi=pl.col("v_f_raise_multi_ab") + pl.col("v_f_raise_multi_ba"),
        hu_check_n=pl.col("hu_ab") * (pl.col("hu_check_a") + pl.col("hu_check_b")),
        hu_aggr_n=pl.col("hu_ab") * (pl.col("hu_aggr_a") + pl.col("hu_aggr_b")),
        o_fold_n=pl.col("o_fold_a") + pl.col("o_fold_b"),
        aggr_n=pl.col("n_raise_a") + pl.col("n_raise_b"),
        allin_n=pl.col("n_allin_a") + pl.col("n_allin_b"),
        fold_best_any=pl.max_horizontal("a_fold_best", "b_fold_best"),
        fold_better_any=pl.max_horizontal("a_fold_better", "b_fold_better"),
        pre_weak_raise_n=pl.col("pre_weak_raise_a") + pl.col("pre_weak_raise_b"),
        weak_aggr_n=pl.col("weak_aggr_a") + pl.col("weak_aggr_b"),
        contrib_min=pl.min_horizontal("contrib_bb_a", "contrib_bb_b"),
    )


MEANS = ["transfer", "both_vpip", "both_sd", "one_fold", "hu_ab", "both_aggr", "both_aggr_multi", "gap_bb", "pot_bb",
         "v_call", "v_fold", "v_raise", "v_allin", "v_n", "v_weak_call", "v_strong_fold", "v_raise_multi",
         "hu_check_n", "hu_aggr_n", "o_fold_n", "aggr_n", "allin_n", "fold_best_any", "fold_better_any",
         "pre_weak_raise_n", "weak_aggr_n", "checkdown", "iso_then_hu", "contrib_min", "s_pu"]


def build(phase, tid_lo=0, tid_hi=400):
    t = time.time()
    lf = derive(scan(phase).filter((pl.col("tid") >= tid_lo) & (pl.col("tid") < tid_hi)))
    key = ["pid_a", "pid_b"]
    lf = lf.with_columns(rk=pl.col("s_pu").rank(method="ordinal", descending=True).over(key),
                         n_pair=pl.len().over(key)).filter(pl.col("n_pair") >= MIN_SHARED)
    out = None
    for K in KS:
        sel = lf.filter(pl.col("rk") <= K)
        aggs = [pl.col(c).mean().alias(f"c{K}_{c}") for c in MEANS]
        aggs += [(pl.col("v_call").sum() / pl.max_horizontal(pl.col("v_n").sum(), 1.0)).alias(f"c{K}_call_rate"),
                 (pl.col("v_fold").sum() / pl.max_horizontal(pl.col("v_n").sum(), 1.0)).alias(f"c{K}_fold_rate"),
                 (pl.col("v_raise").sum() / pl.max_horizontal(pl.col("v_n").sum(), 1.0)).alias(f"c{K}_raise_rate"),
                 (pl.col("hu_check_n").sum() / pl.max_horizontal(pl.col("hu_ab").sum(), 1.0)).alias(f"c{K}_hu_check_rate"),
                 pl.col("transfer").std().alias(f"c{K}_transfer_std"),
                 (pl.col("t_ab").sum() - pl.col("t_ba").sum()).abs().alias(f"c{K}_net_flow"),
                 (pl.col("rk").filter(pl.col("s_pu") > 0.8).len()).alias(f"c{K}_n80")]
        g = sel.group_by(key).agg(aggs)
        out = g if out is None else out.join(g, on=key, how="outer_coalesce")
    return out.collect()


def main():
    phases = ["development"] if FRAC < 1.0 else ["development", "evaluation"]
    for phase in phases:
        t = time.time()
        f = pl.concat([build(phase, lo, lo + 50) for lo in range(0, 400, 50)])
        f.write_parquet(WORK / f"cond_{phase}{SUFFIX}.parquet")
        print(phase, f.shape, f"{time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
