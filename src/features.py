"""Step 1b: aggregate the pair x hand table into pair-level features.

Output: work/pairs_{phase}.parquet with one row per candidate pair (shared >= MIN_SHARED).
Direction-specific behaviour is expressed symmetrically (max/min over the two
directions) and oriented by chip flow (loser -> winner).
"""
import glob, time, os
import numpy as np
import polars as pl
from config import WORK, MIN_SHARED

from build_pairhand import POL_SPLIT
POL = os.environ.get("POL", "1") == "1"
POL_CTX2 = os.environ.get("POL_CTX2", "0") == "1"
POL_COLS = ["surprise", "surp_fold", "surp_call", "surp_aggr", "dev_passive", "dev_fold"]

T1 = ["n_fold", "n_call", "n_raise", "n_check", "n_allin", "facing", "f_fold", "f_call", "f_raise", "f_allin",
      "f_strong_fold", "f_weak_call", "f_weak_aggr", "aggr_multi", "hu_act", "hu_check", "hu_aggr", "hu_call",
      "hu_fold", "hu_allin", "aggr_amt_bb", "aggr_pot_ratio", "weak_aggr", "pre_raise", "pre_call", "n_act", "max_amt_bb",
      "aggr_pre", "aggr_post", "aggr_river", "f_fold_after_aggr", "pre_weak_raise", "f_raise_pre_multi"] + POL_COLS + POL_SPLIT
T2 = ["v_f_fold", "v_f_call", "v_f_raise", "v_f_allin", "v_f_strong_fold", "v_f_weak_call", "v_f_weak_aggr",
      "v_f_raise_multi", "v_f_call_hu", "v_f_fold_hu", "v_f_tocall_bb", "v_f_call_amt_bb", "v_n",
      "v_f_fold_post", "v_f_call_post", "v_f_raise_post", "v_f_fold_river", "v_f_call_river",
      "v_f_fold_after_aggr", "v_f_raise_pre_multi", "v_f_fold_pre"] + ["v_" + c for c in POL_COLS] \
     + ["al_" + c for c in POL_COLS] + ["al_n"] \
     + ["af_" + c for c in POL_COLS] + ["af_n"] + ["bp_" + c for c in POL_COLS] + ["bp_n"] \
     + ["v_" + c for c in POL_SPLIT] + ["al_" + c for c in POL_SPLIT]
T3 = ["o_fold", "o_call", "o_raise", "o_n"]
WIN = 25  # rolling window (hands) for episodic features


import os
FRAC = float(os.environ.get("SUBSAMPLE_FRAC", "1.0"))
SUB_SEED = int(os.environ.get("SUBSAMPLE_SEED", "0"))
SUFFIX = "" if FRAC >= 1.0 else f"_sub{SUB_SEED}"


def subsample(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Keep a deterministic random fraction of hands (same subset for every pair in a hand)."""
    if FRAC >= 1.0:
        return lf
    h = pl.col("hand_id").hash(seed=SUB_SEED) % 10_000
    return lf.filter(h < int(FRAC * 10_000))


def load_pairhand(phase):
    lf = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == phase)
    return subsample(lf)


def aggregate(phase, tid_lo=0, tid_hi=400):
    t = time.time()
    lf = load_pairhand(phase).filter((pl.col("tid") >= tid_lo) & (pl.col("tid") < tid_hi))
    # per-hand helper columns
    weak_a, weak_b = pl.col("chen_a") <= 2, pl.col("chen_b") <= 2
    strong_a, strong_b = pl.col("chen_a") >= 8, pl.col("chen_b") >= 8
    lf = lf.with_columns(
        transfer=pl.max_horizontal("t_ab", "t_ba"),
        pot_when_both=pl.when(pl.col("both_vpip") > 0).then(pl.col("pot_bb")).otherwise(0.0),
        a_win_b_lose=((pl.col("net_bb_a") > 0) & (pl.col("net_bb_b") < 0)).cast(pl.Float32),
        b_win_a_lose=((pl.col("net_bb_b") > 0) & (pl.col("net_bb_a") < 0)).cast(pl.Float32),
        hu_check_ab=pl.col("hu_ab") * (pl.col("hu_check_a") + pl.col("hu_check_b")),
        hu_aggr_ab=pl.col("hu_ab") * (pl.col("hu_aggr_a") + pl.col("hu_aggr_b")),
        hu_allin_ab=pl.col("hu_ab") * (pl.col("hu_allin_a") + pl.col("hu_allin_b")),
        hu_act_ab=pl.col("hu_ab") * (pl.col("hu_act_a") + pl.col("hu_act_b")),
        hu_pot=pl.col("hu_ab") * pl.col("pot_bb"),
        hu_sd=pl.col("hu_ab") * pl.col("both_sd"),
        # weak / strong entries with and without partner in the pot
        a_weak_in_with_b=(pl.col("vpip_a") * weak_a.cast(pl.Float32) * pl.col("vpip_b")),
        a_weak_in_wo_b=(pl.col("vpip_a") * weak_a.cast(pl.Float32) * (1 - pl.col("vpip_b"))),
        b_weak_in_with_a=(pl.col("vpip_b") * weak_b.cast(pl.Float32) * pl.col("vpip_a")),
        b_weak_in_wo_a=(pl.col("vpip_b") * weak_b.cast(pl.Float32) * (1 - pl.col("vpip_a"))),
        a_strong_fold_hu=(pl.col("hu_ab") * pl.col("folded_a") * strong_a.cast(pl.Float32)),
        b_strong_fold_hu=(pl.col("hu_ab") * pl.col("folded_b") * strong_b.cast(pl.Float32)),
        sd_loser_chen_gap=pl.when(pl.col("both_sd") > 0).then(
            pl.when(pl.col("net_bb_a") < pl.col("net_bb_b")).then(pl.col("chen_a") - pl.col("chen_b")).otherwise(pl.col("chen_b") - pl.col("chen_a"))
        ).otherwise(0.0),
        vpip_b_only=pl.col("vpip_b") * (1 - pl.col("vpip_a")), vpip_a_only=pl.col("vpip_a") * (1 - pl.col("vpip_b")),
        big_transfer=(pl.max_horizontal("t_ab", "t_ba") >= 20).cast(pl.Float32),
        hu_pot_start_ab=pl.col("hu_ab") * pl.col("hu_pot_start"),
        fold_best_any=pl.max_horizontal("a_fold_best", "b_fold_best"),
        fold_better_any=pl.max_horizontal("a_fold_better", "b_fold_better"),
        raise_war=(pl.col("n_pre_raises") >= 3).cast(pl.Float32),
        pair_raise_war=((pl.col("n_pre_raises") >= 3) & (pl.col("aggr_pre_a") > 0) & (pl.col("aggr_pre_b") > 0)).cast(pl.Float32),
        weak_first_aggr=(pl.col("a_first_aggr") * (pl.col("chen_a") <= 3).cast(pl.Float32) + pl.col("b_first_aggr") * (pl.col("chen_b") <= 3).cast(pl.Float32)),
    )
    # episodic rolling features (sorted by time within pair)
    lf = lf.sort("pid_a", "pid_b", "started_at")
    key = ["pid_a", "pid_b"]
    roll_src = {"transfer": "transfer", "both_vpip": "both_vpip", "hu_ab": "hu_ab", "vcall": None}
    lf = lf.with_columns(
        polv=(pl.col("v_surprise_ab") + pl.col("v_surprise_ba")),
        # both partners deviate in the same hand: one-sided oddity is ordinary, a coordinated
        # response is not. dev_pair also tracks whether the deviation is passive on both sides.
        dev_both=((pl.col("surprise_a") > 1.0) & (pl.col("surprise_b") > 1.0)).cast(pl.Float32),
        dev_one=(((pl.col("surprise_a") > 1.0).cast(pl.Int8) + (pl.col("surprise_b") > 1.0).cast(pl.Int8)) == 1).cast(pl.Float32),
        dev_prod=(pl.col("surprise_a") * pl.col("surprise_b")),
        dev_min=pl.min_horizontal("surprise_a", "surprise_b"),
        pass_both=((pl.col("dev_passive_a") > 0.3) & (pl.col("dev_passive_b") > 0.3)).cast(pl.Float32),
        # the chip loser deviates while the winner does not: the signature of a one-way transfer
        loser_dev=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("surprise_a")).otherwise(pl.col("surprise_b")),
        winner_dev=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("surprise_b")).otherwise(pl.col("surprise_a")),
        polal=(pl.col("al_surprise_ab") + pl.col("al_surprise_ba")),
        polpass=(pl.col("v_dev_passive_ab") + pl.col("v_dev_passive_ba")),
        vcall=(pl.col("v_f_call_ab") + pl.col("v_f_call_ba")),
        vfold=(pl.col("v_f_fold_ab") + pl.col("v_f_fold_ba")),
        vraise=(pl.col("v_f_raise_ab") + pl.col("v_f_raise_ba")),
        bam=pl.col("both_aggr_multi"),
    ).with_columns(
        r_transfer=pl.col("transfer").rolling_mean(WIN, min_samples=10).over(key),
        r_both_vpip=pl.col("both_vpip").rolling_mean(WIN, min_samples=10).over(key),
        r_hu=pl.col("hu_ab").rolling_mean(WIN, min_samples=10).over(key),
        r_vcall=pl.col("vcall").rolling_mean(WIN, min_samples=10).over(key),
        r_bam=pl.col("bam").rolling_mean(WIN, min_samples=10).over(key),
        r_sd=pl.col("both_sd").rolling_mean(WIN, min_samples=10).over(key),
        r_polv=pl.col("polv").rolling_mean(WIN, min_samples=10).over(key),
        r_polal=pl.col("polal").rolling_mean(WIN, min_samples=10).over(key),
        r_polpass=pl.col("polpass").rolling_mean(WIN, min_samples=10).over(key),
        r10_polv=pl.col("polv").rolling_mean(10, min_samples=5).over(key),
        r10_transfer=pl.col("transfer").rolling_mean(10, min_samples=5).over(key),
        r10_vcall=pl.col("vcall").rolling_mean(10, min_samples=5).over(key),
        r10_hu=pl.col("hu_ab").rolling_mean(10, min_samples=5).over(key),
        r10_bam=pl.col("bam").rolling_mean(10, min_samples=5).over(key),
        r50_transfer=pl.col("transfer").rolling_mean(50, min_samples=20).over(key),
        r50_vcall=pl.col("vcall").rolling_mean(50, min_samples=20).over(key),
        r50_both_vpip=pl.col("both_vpip").rolling_mean(50, min_samples=20).over(key),
        r50_bam=pl.col("bam").rolling_mean(50, min_samples=20).over(key),
        idx=pl.int_range(pl.len()).over(key),
        n_pair=pl.len().over(key),
    ).with_columns(early=(pl.col("idx") < 0.3 * pl.col("n_pair")).cast(pl.Float32),
                   frac=(pl.col("idx") / pl.col("n_pair")).cast(pl.Float32))

    sums = {}
    for c in ["t_ab", "t_ba", "both_vpip", "both_sd", "one_fold", "hu_ab", "both_aggr", "both_aggr_multi", "gap_bb",
              "pot_when_both", "a_win_b_lose", "b_win_a_lose", "hu_check_ab", "hu_aggr_ab", "hu_allin_ab", "hu_act_ab",
              "hu_pot", "hu_sd", "a_weak_in_with_b", "a_weak_in_wo_b", "b_weak_in_with_a", "b_weak_in_wo_a",
              "a_strong_fold_hu", "b_strong_fold_hu", "sd_loser_chen_gap", "vpip_a_only", "vpip_b_only", "vpip_a", "vpip_b",
              "dev_both", "dev_one", "dev_prod", "dev_min", "pass_both", "loser_dev", "winner_dev",
              "big_transfer", "transfer", "iso_over_limp_a", "iso_over_limp_b", "a_fold_best", "b_fold_best", "a_fold_better",
              "b_fold_better", "a_best", "b_best", "checkdown", "iso_then_hu", "hu_fold_best", "a_first_aggr", "b_first_aggr",
              "has_board", "hu_pot_start_ab", "fold_best_any", "fold_better_any", "raise_war", "pair_raise_war", "weak_first_aggr",
              "n_pre_raises", "n_raisers"]:
        sums[c] = pl.col(c).sum()
    for c in T1:
        sums[c + "_a"] = pl.col(c + "_a").sum(); sums[c + "_b"] = pl.col(c + "_b").sum()
    for c in T2:
        sums[c + "_ab"] = pl.col(c + "_ab").sum(); sums[c + "_ba"] = pl.col(c + "_ba").sum()
    for c in T3:
        sums[c + "_a"] = pl.col(c + "_a").sum(); sums[c + "_b"] = pl.col(c + "_b").sum()
    extra = {
        "shared": pl.len(), "max_t_ab": pl.col("t_ab").max(), "max_t_ba": pl.col("t_ba").max(),
        "transfer_p90": pl.col("transfer").quantile(0.9), "big_bb": pl.col("big_blind").first(),
        "early_transfer": (pl.col("transfer") * pl.col("early")).sum(), "early_both_vpip": (pl.col("both_vpip") * pl.col("early")).sum(),
        "early_n": pl.col("early").sum(),
        "rmax_transfer": pl.col("r_transfer").max(), "rmax_both_vpip": pl.col("r_both_vpip").max(), "rmax_hu": pl.col("r_hu").max(),
        "rmax_polv": pl.col("r_polv").max(), "rmax_polal": pl.col("r_polal").max(),
        "rmax_polpass": pl.col("r_polpass").max(), "r10max_polv": pl.col("r10_polv").max(),
        "rtop3_polv": pl.col("r_polv").top_k(3).mean(), "rtop3_polal": pl.col("r_polal").top_k(3).mean(),
        "early_polv": (pl.col("polv") * pl.col("early")).sum(), "polv_sum": pl.col("polv").sum(),
        "rmax_vcall": pl.col("r_vcall").max(), "rmax_bam": pl.col("r_bam").max(), "rmax_sd": pl.col("r_sd").max(),
        "r10max_transfer": pl.col("r10_transfer").max(), "r10max_vcall": pl.col("r10_vcall").max(), "r10max_hu": pl.col("r10_hu").max(),
        "r10max_bam": pl.col("r10_bam").max(), "r50max_transfer": pl.col("r50_transfer").max(), "r50max_vcall": pl.col("r50_vcall").max(),
        "r50max_both_vpip": pl.col("r50_both_vpip").max(), "r50max_bam": pl.col("r50_bam").max(),
        "r_transfer_top3": pl.col("r_transfer").top_k(3).mean(), "r_vcall_top3": pl.col("r_vcall").top_k(3).mean(),
        "argmax_transfer_frac": pl.col("frac").filter(pl.col("r_transfer") == pl.col("r_transfer").max()).first(),
        "argmax_vcall_frac": pl.col("frac").filter(pl.col("r_vcall") == pl.col("r_vcall").max()).first(),
        "late_transfer": (pl.col("transfer") * (pl.col("frac") >= 0.7).cast(pl.Float32)).sum() / pl.max_horizontal((pl.col("frac") >= 0.7).sum(), 1),
        "tid": pl.col("tid").first(),
    }
    # polars group_by does not preserve row order; without the sort the row order of
    # pairs_*.parquet changes between runs, which changes the CV fold assignment.
    g = (lf.group_by(key).agg([v.alias(k) for k, v in sums.items()] + [v.alias(k) for k, v in extra.items()])
         .filter(pl.col("shared") >= MIN_SHARED).sort(key).collect())
    print(phase, f"tid[{tid_lo},{tid_hi}) aggregated", g.shape, f"{time.time()-t:.0f}s", flush=True)
    return derive(g)


def _rate(num, den):
    return pl.col(num) / pl.max_horizontal(pl.col(den), 1.0)


def derive(g: pl.DataFrame) -> pl.DataFrame:
    n = pl.col("shared")
    out = {}
    out["log_shared"] = n.log()
    out["gross"] = (pl.col("t_ab") + pl.col("t_ba")) / n
    out["net_flow"] = (pl.col("t_ab") - pl.col("t_ba")).abs() / n
    out["imb"] = pl.max_horizontal("t_ab", "t_ba") / (pl.col("t_ab") + pl.col("t_ba") + 1e-6)
    out["max_t"] = pl.max_horizontal("max_t_ab", "max_t_ba")
    out["transfer_p90"] = pl.col("transfer_p90")
    out["big_transfer_rate"] = pl.col("big_transfer") / n
    for c in ["both_vpip", "both_sd", "one_fold", "hu_ab", "both_aggr", "both_aggr_multi", "gap_bb", "vpip_a_only", "vpip_b_only"]:
        out[c + "_r"] = pl.col(c) / n
    out["wl_max"] = pl.max_horizontal("a_win_b_lose", "b_win_a_lose") / n
    out["wl_min"] = pl.min_horizontal("a_win_b_lose", "b_win_a_lose") / n
    out["pot_when_both"] = pl.col("pot_when_both") / pl.max_horizontal(pl.col("both_vpip"), 1.0)
    out["sd_in_hu"] = pl.col("hu_sd") / pl.max_horizontal(pl.col("hu_ab"), 1.0)
    out["hu_pot"] = pl.col("hu_pot") / pl.max_horizontal(pl.col("hu_ab"), 1.0)
    for c in ["hu_check_ab", "hu_aggr_ab", "hu_allin_ab"]:
        out[c + "_r"] = pl.col(c) / pl.max_horizontal(pl.col("hu_act_ab"), 1.0)
    out["hu_check_per_hand"] = pl.col("hu_check_ab") / pl.max_horizontal(pl.col("hu_ab"), 1.0)
    out["strong_fold_hu_max"] = pl.max_horizontal("a_strong_fold_hu", "b_strong_fold_hu") / pl.max_horizontal(pl.col("hu_ab"), 1.0)
    out["sd_loser_chen_gap"] = pl.col("sd_loser_chen_gap") / pl.max_horizontal(pl.col("both_sd"), 1.0)
    # weak entries with vs without partner
    a_w = pl.col("a_weak_in_with_b") / pl.max_horizontal(pl.col("vpip_b"), 1.0) - pl.col("a_weak_in_wo_b") / pl.max_horizontal(n - pl.col("vpip_b"), 1.0)
    b_w = pl.col("b_weak_in_with_a") / pl.max_horizontal(pl.col("vpip_a"), 1.0) - pl.col("b_weak_in_wo_a") / pl.max_horizontal(n - pl.col("vpip_a"), 1.0)
    out["weak_entry_diff_max"] = pl.max_horizontal(a_w, b_w); out["weak_entry_diff_min"] = pl.min_horizontal(a_w, b_w)
    # vpip conditional on partner in pot (follow rate)
    fa = pl.col("both_vpip") / pl.max_horizontal(pl.col("vpip_b"), 1.0) - pl.col("vpip_a_only") / pl.max_horizontal(n - pl.col("vpip_b"), 1.0)
    fb = pl.col("both_vpip") / pl.max_horizontal(pl.col("vpip_a"), 1.0) - pl.col("vpip_b_only") / pl.max_horizontal(n - pl.col("vpip_a"), 1.0)
    out["follow_diff_max"] = pl.max_horizontal(fa, fb); out["follow_diff_min"] = pl.min_horizontal(fa, fb)
    # sequence / strength
    hb = pl.max_horizontal(pl.col("has_board"), 1.0)
    out["checkdown_r"] = pl.col("checkdown") / pl.max_horizontal(pl.col("hu_ab"), 1.0)
    out["checkdown_n"] = pl.col("checkdown") / n
    out["iso_then_hu_r"] = pl.col("iso_then_hu") / n
    out["hu_fold_best_r"] = pl.col("hu_fold_best") / pl.max_horizontal(pl.col("hu_ab"), 1.0)
    out["hu_pot_start"] = pl.col("hu_pot_start_ab") / pl.max_horizontal(pl.col("hu_ab"), 1.0)
    out["fold_best_any_r"] = pl.col("fold_best_any") / hb
    out["fold_better_any_r"] = pl.col("fold_better_any") / hb
    out["iso_over_limp_max"] = pl.max_horizontal("iso_over_limp_a", "iso_over_limp_b") / n
    out["iso_over_limp_min"] = pl.min_horizontal("iso_over_limp_a", "iso_over_limp_b") / n
    out["fold_best_max"] = pl.max_horizontal("a_fold_best", "b_fold_best") / hb
    out["fold_best_loser"] = pl.when(pl.col("t_ab") >= pl.col("t_ba")).then(pl.col("a_fold_best")).otherwise(pl.col("b_fold_best")) / hb
    out["fold_better_loser"] = pl.when(pl.col("t_ab") >= pl.col("t_ba")).then(pl.col("a_fold_better")).otherwise(pl.col("b_fold_better")) / hb
    out["best_rate_diff"] = (pl.col("a_best") - pl.col("b_best")).abs() / hb
    out["first_aggr_imb"] = (pl.col("a_first_aggr") - pl.col("b_first_aggr")).abs() / n
    out["raise_war_r"] = pl.col("raise_war") / n
    out["pair_raise_war_r"] = pl.col("pair_raise_war") / n
    out["weak_first_aggr_r"] = pl.col("weak_first_aggr") / n
    out["n_pre_raises_m"] = pl.col("n_pre_raises") / n
    out["n_raisers_m"] = pl.col("n_raisers") / n
    # episodic
    out["early_transfer"] = pl.col("early_transfer") / pl.max_horizontal(pl.col("early_n"), 1.0)
    out["early_both_vpip"] = pl.col("early_both_vpip") / pl.max_horizontal(pl.col("early_n"), 1.0)
    for c in ["dev_both", "dev_one", "pass_both"]:
        out[c + "_r"] = pl.col(c) / n
    out["dev_prod_m"] = pl.col("dev_prod") / n
    out["dev_min_m"] = pl.col("dev_min") / n
    out["dev_both_share"] = pl.col("dev_both") / pl.max_horizontal(pl.col("dev_both") + pl.col("dev_one"), 1.0)
    out["loser_dev_m"] = pl.col("loser_dev") / n
    out["winner_dev_m"] = pl.col("winner_dev") / n
    out["loser_minus_winner_dev"] = (pl.col("loser_dev") - pl.col("winner_dev")) / n
    out["polv_burst"] = pl.col("rmax_polv") / (pl.col("polv_sum") / n + 1e-6)
    out["early_polv_r"] = pl.col("early_polv") / pl.max_horizontal(pl.col("early_n"), 1.0)
    for c in ["rmax_polv", "rmax_polal", "rmax_polpass", "r10max_polv", "rtop3_polv", "rtop3_polal",
              "rmax_transfer", "rmax_both_vpip", "rmax_hu", "rmax_vcall", "rmax_bam", "rmax_sd", "r10max_transfer", "r10max_vcall",
              "r10max_hu", "r10max_bam", "r50max_transfer", "r50max_vcall", "r50max_both_vpip", "r50max_bam", "r_transfer_top3",
              "r_vcall_top3", "argmax_transfer_frac", "argmax_vcall_frac", "late_transfer"]:
        out[c] = pl.col(c)
    out["early_late_ratio"] = (pl.col("early_transfer") / pl.max_horizontal(pl.col("early_n"), 1.0)) / (pl.col("late_transfer") + 0.05)
    # direction-specific rates: x facing partner (v_*_xy) vs x facing others (T1 minus v)
    dir_feats = {}
    for d, me, you in (("ab", "a", "b"), ("ba", "b", "a")):
        vn = pl.max_horizontal(pl.col(f"v_n_{d}"), 1.0)
        on = pl.max_horizontal(pl.col(f"facing_{me}") - pl.col(f"v_n_{d}"), 1.0)
        f = {}
        for act in ["fold", "call", "raise", "allin", "strong_fold", "weak_call", "weak_aggr"]:
            f[f"vp_{act}"] = pl.col(f"v_f_{act}_{d}") / vn
            f[f"vo_{act}"] = (pl.col(f"f_{act}_{me}") - pl.col(f"v_f_{act}_{d}")) / on
            f[f"vd_{act}"] = f[f"vp_{act}"] - f[f"vo_{act}"]
        for act in ["fold_post", "call_post", "raise_post", "fold_river", "call_river", "fold_after_aggr", "raise_pre_multi", "fold_pre"]:
            f[f"vp_{act}"] = pl.col(f"v_f_{act}_{d}") / vn
        if POL:
            # deviation from the counterfactual policy, split by whether the decision faced the partner
            na = pl.max_horizontal(pl.col(f"n_act_{me}"), 1.0)
            oa = pl.max_horizontal(pl.col(f"n_act_{me}") - pl.col(f"v_n_{d}"), 1.0)
            aln = pl.max_horizontal(pl.col(f"al_n_{d}"), 1.0)
            for c in POL_COLS:
                # deviation per decision taken while the partner is still in the hand
                al = pl.col(f"al_{c}_{d}") / aln
                if POL_CTX2:      # position / pot-size split: no gain on the shipped configuration
                    afn = pl.max_horizontal(pl.col(f"af_n_{d}"), 1.0)
                    bpn = pl.max_horizontal(pl.col(f"bp_n_{d}"), 1.0)
                    f[f"polP_{c}_after_partner"] = pl.col(f"af_{c}_{d}") / afn
                    f[f"polB_{c}_bigpot"] = pl.col(f"bp_{c}_{d}") / bpn
                f[f"polA_{c}_while_partner"] = al
                f[f"polA_{c}_gap"] = al - pl.col(f"{c}_{me}") / na
                vp = pl.col(f"v_{c}_{d}") / vn
                vo = (pl.col(f"{c}_{me}") - pl.col(f"v_{c}_{d}")) / oa
                f[f"pol_{c}_vs_partner"] = vp
                f[f"pol_{c}_vs_other"] = vo
                f[f"pol_{c}_diff"] = vp - vo
                f[f"pol_{c}_per_act"] = pl.col(f"{c}_{me}") / na
            for c in POL_SPLIT:   # the same contrasts, preflop and postflop separately
                al = pl.col(f"al_{c}_{d}") / aln
                f[f"polS_{c}_while_partner"] = al
                f[f"polS_{c}_gap"] = al - pl.col(f"{c}_{me}") / na
                vp = pl.col(f"v_{c}_{d}") / vn
                vo = (pl.col(f"{c}_{me}") - pl.col(f"v_{c}_{d}")) / oa
                f[f"polS_{c}_vs_partner"] = vp
                f[f"polS_{c}_diff"] = vp - vo
        f["fold_after_aggr_me"] = pl.col(f"f_fold_after_aggr_{me}") / n
        f["pre_weak_raise_me"] = pl.col(f"pre_weak_raise_{me}") / n
        f["raise_pre_multi_me"] = pl.col(f"f_raise_pre_multi_{me}") / n
        f["aggr_post_me"] = pl.col(f"aggr_post_{me}") / n
        f["aggr_river_me"] = pl.col(f"aggr_river_{me}") / n
        f["aggr_pre_me"] = pl.col(f"aggr_pre_{me}") / n
        f["vp_raise_multi"] = pl.col(f"v_f_raise_multi_{d}") / vn
        f["vp_call_hu"] = pl.col(f"v_f_call_hu_{d}") / vn
        f["vp_fold_hu"] = pl.col(f"v_f_fold_hu_{d}") / vn
        f["vp_tocall_bb"] = pl.col(f"v_f_tocall_bb_{d}") / vn
        f["vp_call_amt"] = pl.col(f"v_f_call_amt_bb_{d}") / pl.max_horizontal(pl.col(f"v_f_call_{d}"), 1.0)
        f["vp_n_per_hand"] = pl.col(f"v_n_{d}") / n
        f["others_fold_to_me"] = pl.col(f"o_fold_{me}") / pl.max_horizontal(pl.col(f"o_n_{me}"), 1.0)
        f["others_n_to_me"] = pl.col(f"o_n_{me}") / n
        f["aggr_multi_me"] = pl.col(f"aggr_multi_{me}") / n
        f["pre_raise_me"] = pl.col(f"pre_raise_{me}") / n
        f["weak_aggr_me"] = pl.col(f"weak_aggr_{me}") / n
        f["aggr_pot_ratio_me"] = pl.col(f"aggr_pot_ratio_{me}") / pl.max_horizontal(pl.col(f"n_raise_{me}"), 1.0)
        f["vpip_me"] = pl.col(f"vpip_{me}") / n
        f["fold_facing_me"] = pl.col(f"f_fold_{me}") / pl.max_horizontal(pl.col(f"facing_{me}"), 1.0)
        dir_feats[d] = f
    loser_is_a = pl.col("t_ab") >= pl.col("t_ba")   # a loses to b
    for k in dir_feats["ab"]:
        x, y = dir_feats["ab"][k], dir_feats["ba"][k]
        out[k + "_max"] = pl.max_horizontal(x, y)
        out[k + "_min"] = pl.min_horizontal(x, y)
        out[k + "_loser"] = pl.when(loser_is_a).then(x).otherwise(y)   # behaviour of the chip loser facing the winner
        out[k + "_winner"] = pl.when(loser_is_a).then(y).otherwise(x)
    feat = g.select(["pid_a", "pid_b", "shared", "tid", "big_bb"] + [v.alias(k) for k, v in out.items()])
    return feat.fill_nan(0.0).fill_null(0.0)


def main():
    for phase in (["development"] if FRAC < 1.0 else ["development", "evaluation"]):
        # aggregate per chunk of tables to bound memory (pairs never span tables)
        f = pl.concat([aggregate(phase, lo, lo + 50) for lo in range(0, 400, 50)])
        f.write_parquet(WORK / f"pairs_{phase}{SUFFIX}.parquet")
        print(phase, f.shape, flush=True)


if __name__ == "__main__":
    main()
