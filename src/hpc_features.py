"""Within-pair CONTRAST of the hand-level PU scores. The pair model only sees absolute aggregates
(hpu_max/top3/...); missed positives have evidence hands that rank at the top of their own pair but with
moderate absolute scores. Output: work/hpc_{phase}.parquet with columns hpc_*."""
import time
import polars as pl
from config import WORK
t = time.time()
for phase, fn in (("development", "handpu_dev_hands.parquet"), ("evaluation", "handpu_eval_hands.parquet")):
    lf = pl.scan_parquet(WORK / fn)
    if phase == "development":
        # the hands of the pairs the hand-PU model was trained on must use their out-of-fold scores
        oo = pl.scan_parquet(WORK / "handpu_train_oof.parquet")
        oc = [c for c in oo.collect_schema().names() if c.startswith("s_pu")]
        oo = oo.select(["pid_a", "pid_b", "hand_id"] + [pl.col(c).alias(c + "_oof") for c in oc]).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
        lf = lf.join(oo, on=["pid_a", "pid_b", "hand_id"], how="left").with_columns([pl.coalesce(c + "_oof", c).alias(c) for c in oc]).drop([c + "_oof" for c in oc])
    aggs = [pl.len().alias("hpc_n")]
    for c in ("s_pu", "s_pu_coor", "s_pu_dire", "s_pu_soft"):
        s = pl.col(c); k = c.replace("s_pu", "hpc")
        top3 = s.top_k(3).mean(); top1 = s.max(); med = s.median(); mean = s.mean(); sd = s.std() + 1e-6
        aggs += [(top3 - med).alias(f"{k}_gap3"), ((top3 - mean) / sd).alias(f"{k}_z3"), ((top1 - mean) / sd).alias(f"{k}_z1"),
                 (s.top_k(3).sum() / (s.sum() + 1e-6)).alias(f"{k}_share3"), (top1 - s.quantile(0.9)).alias(f"{k}_max_q90"),
                 (s.top_k(5).mean() - s.quantile(0.75)).alias(f"{k}_gap5_q75"), (s.rank(descending=True) <= 3).cast(pl.Float32).alias("_tmp").sum().alias(f"{k}_tmp")]
    g = lf.group_by("pid_a", "pid_b").agg(aggs).sort("pid_a", "pid_b").collect()
    g = g.select([c for c in g.columns if not c.endswith("_tmp")])
    g.write_parquet(WORK / f"hpc_{phase}.parquet"); print(phase, g.shape, f"{time.time()-t:.0f}s", flush=True)
