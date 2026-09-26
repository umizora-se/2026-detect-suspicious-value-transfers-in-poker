"""Item 5: direction-agreement PAIR features. For each pair, take its top-K hands by the hand-PU score (OOF for trained pairs)
and measure how consistently they share the direction properties (who lost / led / showed down / folded). Planted pairs'
evidence hands agree; a random pair's top hands do not. Output: work/dir_{phase}.parquet (dir_*)."""
import time, polars as pl, glob
from config import WORK, MIN_SHARED
t = time.time()
PROPS = {"a_lost": (pl.col("net_bb_a") < pl.col("net_bb_b")), "a_first": pl.col("a_first_aggr") > 0, "a_sd": pl.col("sd_a") > 0,
         "a_folded": pl.col("folded_a") > 0, "hu_ab": pl.col("hu_ab") > 0, "both_sd": (pl.col("sd_a") > 0) & (pl.col("sd_b") > 0)}
for phase, fn in (("development", "handpu_dev_hands.parquet"), ("evaluation", "handpu_eval_hands.parquet")):
    sc = pl.scan_parquet(WORK / fn).select("pid_a", "pid_b", "hand_id", "s_pu")
    if phase == "development":
        oo = pl.scan_parquet(WORK / "handpu_train_oof.parquet").select("pid_a", "pid_b", "hand_id", s_oof=pl.col("s_pu")).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
        sc = sc.join(oo, on=["pid_a", "pid_b", "hand_id"], how="left").with_columns(s_pu=pl.coalesce("s_oof", "s_pu")).drop("s_oof")
    lf = (pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == phase)
            .select("pid_a", "pid_b", "hand_id", "net_bb_a", "net_bb_b", "a_first_aggr", "sd_a", "sd_b", "folded_a", "hu_ab")
            .with_columns([v.cast(pl.Float32).alias(k) for k, v in PROPS.items()]).select(["pid_a", "pid_b", "hand_id"] + list(PROPS))
            .join(sc, on=["pid_a", "pid_b", "hand_id"], how="inner"))
    lf = lf.with_columns(rk=pl.col("s_pu").rank(descending=True, method="ordinal").over(["pid_a", "pid_b"]))
    aggs = [pl.len().alias("dir_n")]
    for K in (5, 10):
        for k in PROPS:
            m = pl.col(k).filter(pl.col("rk") <= K).mean()
            aggs.append(pl.max_horizontal(m, 1 - m).alias(f"dir_{k}_agree{K}"))
    g = lf.group_by("pid_a", "pid_b").agg(aggs).filter(pl.col("dir_n") >= MIN_SHARED)
    g = g.with_columns([pl.mean_horizontal([pl.col(f"dir_{k}_agree{K}") for k in PROPS]).alias(f"dir_mean_agree{K}") for K in (5, 10)]).drop("dir_n")
    out = g.sort("pid_a", "pid_b").collect(); out.write_parquet(WORK / f"dir_{phase}.parquet"); print(phase, out.shape, f"{time.time()-t:.0f}s", flush=True)
