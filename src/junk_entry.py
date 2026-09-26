"""Public-notebook idea: honest VPIP is almost card-determined, so BOTH partners entering a pot with junk is a sharp joint
deviation. (1) verify the claim, (2) add per-hand junk-entry features to the evidence ranker and test (paired, 2 seed sets)."""
import glob, numpy as np, pandas as pd, polars as pl
from config import DATA, WORK, SEED
from ranker_ablate import load, cv, BASE
from evidence import map5_from_scores, CONS_PROPS
import stage2_experiment as S
from stage2_experiment import stage2
from cons_expand import make_consensus
# (1) P(vpip | chen bucket) over all seats, from pairhand-independent raw data
players = pl.read_parquet(WORK / "players_map.parquet")
from policy import chen_col
seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "hole_card_1", "hole_card_2", "total_contribution"]).join(players, on="player_id")
hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "big_blind"])
act = pl.read_parquet(DATA / "actions.parquet", columns=["hand_id", "player_id", "street", "action"]).filter((pl.col("street") == "preflop") & pl.col("action").is_in(["call", "bet", "raise", "all_in"]))
vp = act.select("hand_id", "player_id").unique().with_columns(vpip=pl.lit(1, pl.Int8))
s = seats.join(vp, on=["hand_id", "player_id"], how="left").with_columns(vpip=pl.col("vpip").fill_null(0), chen=chen_col("hole_card_1", "hole_card_2"))
tab = s.with_columns(cb=pl.col("chen").round(0)).group_by("cb").agg(p_vpip=pl.col("vpip").mean(), n=pl.len()).sort("cb")
print("(1) P(vpip | Chen):", {float(r["cb"]): round(r["p_vpip"], 3) for r in tab.iter_rows(named=True)})
pv = dict(zip(tab["cb"].to_list(), tab["p_vpip"].to_list()))
# (2) per (pair, hand) junk-entry features for the positive pairs
ph, rel, F, RELF = load()
keys = pl.DataFrame(ph[["pid_a", "pid_b", "hand_id"]]).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
raw = (pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == "development")
         .select("pid_a", "pid_b", "hand_id", "vpip_a", "vpip_b", "chen_a", "chen_b").join(keys.lazy(), on=["pid_a", "pid_b", "hand_id"]).collect().to_pandas())
ph2 = ph.merge(raw, on=["pid_a", "pid_b", "hand_id"], how="left", suffixes=("", "_raw"))
for x in ("a", "b"):
    p = ph2[f"chen_{x}"].round(0).map(pv).fillna(0.5).clip(1e-3, 1 - 1e-3)
    ph2[f"jk_surp_{x}"] = np.where(ph2[f"vpip_{x}"] > 0, -np.log(p), -np.log(1 - p))          # surprise of the entry decision
    ph2[f"jk_loose_{x}"] = np.where(ph2[f"vpip_{x}"] > 0, -np.log(p), 0.0)                       # surprise of ENTERING only
    ph2[f"jk_junk_{x}"] = (ph2[f"vpip_{x}"] > 0) * (8 - ph2[f"chen_{x}"]).clip(lower=0)
ph2["jk_loose_sum"] = ph2.jk_loose_a + ph2.jk_loose_b; ph2["jk_loose_min"] = ph2[["jk_loose_a", "jk_loose_b"]].min(axis=1); ph2["jk_loose_prod"] = ph2.jk_loose_a * ph2.jk_loose_b
ph2["jk_junk_min"] = ph2[["jk_junk_a", "jk_junk_b"]].min(axis=1); ph2["jk_junk_sum"] = ph2.jk_junk_a + ph2.jk_junk_b; ph2["jk_surp_sum"] = ph2.jk_surp_a + ph2.jk_surp_b
ph2["jk_tight_max"] = np.maximum(ph2.jk_surp_a - ph2.jk_loose_a, ph2.jk_surp_b - ph2.jk_loose_b)   # folding a strong hand preflop
JK = ["jk_loose_sum", "jk_loose_min", "jk_loose_prod", "jk_junk_min", "jk_junk_sum", "jk_surp_sum", "jk_tight_max"]
print("(2) planted vs other hands of positive pairs:"); print(ph2.groupby("y")[JK].mean().round(3).to_string())
g = ph2.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values; ev = lambda s_: round(map5_from_scores(ph2, s_, rel), 4)
for c in JK: print(f"   rule {c:14s} alone MAP@5 {ev(ph2[c].values)}")
S.ph = ph2; S3 = (SEED, 7, 2024); ETp = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
for name, Fx, props in (("current", F, CONS_PROPS), ("+ junk-entry ranker feats", F + JK, CONS_PROPS), ("+ junk feats + consensus(jk_loose_min)", F + JK, CONS_PROPS + ["jk_loose_min"])):
    r1, s1 = cv(ph2, rel, Fx, seeds=S3); r2, et = cv(ph2, rel, Fx, params=ETp, seeds=S3)
    S.F = Fx; S.consensus = make_consensus(props); out = []
    for seeds in ((SEED,), (11, 99, 3)):
        _, two = stage2(s1, K=12, trunc=10, seeds=seeds); out.append(ev(0.5 * rn(two) + 0.5 * rn(et)))
    print(f"{name:42s} stage1 {r1['all']} / ET {r2['all']}  blend seed42 {out[0]}  seeds(11,99,3) {out[1]}", flush=True)
