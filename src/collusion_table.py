"""Collusion tables (Mazrooei, Archibald & Bowling, AAAI 2013): for every action of player k, the change in every player j's
value, with V_j(h) = P(j wins | h) * pot(h) - contribution_j(h) and P(j wins) = 1 if j is the best hand among the live players.
C(j,k) per hand = sum over k's actions of dV_j. Pair scores: mutual benefit C(a,b)+C(b,a), self-harm C(a,a)+C(b,b),
Total Impact = all four, Marginal Impact = [C(b,a) - mean_i C(i,a)] + [C(a,b) - mean_j C(j,b)] (benefit to the partner minus
average benefit to the others).  -> work/ct_{phase}{suffix}.parquet (pair features) and work/ct_hand.parquet (per hand-pair)"""
import time, glob, numpy as np, pandas as pd, polars as pl
from config import DATA, WORK, MIN_SHARED
from features import subsample, FRAC, SUFFIX
t = time.time()
players = pl.read_parquet(WORK / "players_map.parquet")
hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "big_blind", "phase"])
seats = (pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "hole_card_1", "hole_card_2"]).join(players, on="player_id").drop("player_id"))
from policy import chen_col
seats = seats.with_columns(chen=chen_col("hole_card_1", "hole_card_2").cast(pl.Float32)).drop("hole_card_1", "hole_card_2")
st = pl.read_parquet(WORK / "street_strength.parquet").select("hand_id", "pid", "street_n", "hr")
act = (pl.read_parquet(DATA / "actions.parquet", columns=["hand_id", "action_no", "player_id", "street", "action", "amount", "pot_before", "to_call"])
         .join(players, on="player_id").drop("player_id").join(hands, on="hand_id"))
act = act.with_columns(street_n=pl.col("street").replace_strict({"preflop": 0, "flop": 3, "turn": 4, "river": 5}, return_dtype=pl.Int8),
                       is_fold=(pl.col("action") == "fold"), amt=pl.col("amount").fill_null(0).cast(pl.Float64), pot=pl.col("pot_before").cast(pl.Float64))
folds = act.filter(pl.col("is_fold")).group_by("hand_id", "pid").agg(fold_no=pl.col("action_no").min())
# strength of every seated player at every street: hr (lower = better) from street_strength; preflop from Chen
strength = seats.select("hand_id", "pid", "chen").join(pl.DataFrame({"street_n": [0, 3, 4, 5]}).with_columns(pl.col("street_n").cast(pl.Int8)), how="cross") \
                .join(st, on=["hand_id", "pid", "street_n"], how="left") \
                .with_columns(s=pl.when(pl.col("street_n") == 0).then(7462 * (1 - pl.col("chen").clip(-2, 20) / 22)).otherwise(pl.col("hr").cast(pl.Float64)).cast(pl.Float32)).select("hand_id", "pid", "street_n", "s")
strength = strength.with_columns(s=pl.col("s").fill_null(7462.0))
act = act.with_columns(hb=(pl.col("hand_id").hash(seed=3) % 10).cast(pl.Int8))
parts = []
for b in range(10):
    a = act.filter(pl.col("hb") == b).select("hand_id", "action_no", "pid", "street_n", "is_fold", "amt", "pot", "big_blind", "phase")
    # actor's strength and the live set: expand to all seated players j
    r = a.join(strength.rename({"pid": "pid_j", "s": "s_j"}), on=["hand_id", "street_n"]).join(folds.rename({"pid": "pid_j", "fold_no": "fold_j"}), on=["hand_id", "pid_j"], how="left")
    r = r.with_columns(live_j=(pl.col("fold_j").is_null() | (pl.col("fold_j") > pl.col("action_no"))))
    # best live strength before the action, and best live strength excluding the actor (after a fold)
    best = r.filter(pl.col("live_j")).group_by("hand_id", "action_no").agg(best_all=pl.col("s_j").min(), n_live=pl.len(),
                                                                          best_wo_actor=pl.col("s_j").filter(pl.col("pid_j") != pl.col("pid")).min())
    r = r.join(best, on=["hand_id", "action_no"]).with_columns(
        p_before=(pl.col("live_j") & (pl.col("s_j") <= pl.col("best_all"))).cast(pl.Float64),
        p_after=pl.when(pl.col("is_fold")).then((pl.col("live_j") & (pl.col("pid_j") != pl.col("pid")) & (pl.col("s_j") <= pl.col("best_wo_actor"))).cast(pl.Float64))
                  .otherwise((pl.col("live_j") & (pl.col("s_j") <= pl.col("best_all"))).cast(pl.Float64)),
        pot_after=pl.when(pl.col("is_fold")).then(pl.col("pot")).otherwise(pl.col("pot") + pl.col("amt")))
    # dV_j for j != actor: equity value change (contribution unchanged); for the actor: the amount is also a cost
    r = r.with_columns(dv=(pl.col("p_after") * pl.col("pot_after") - pl.col("p_before") * pl.col("pot")
                           - pl.when(pl.col("pid_j") == pl.col("pid")).then(pl.col("amt")).otherwise(0.0)) / pl.col("big_blind"))
    ct = r.group_by("hand_id", "phase", "pid_j", pl.col("pid").alias("pid_k")).agg(c=pl.col("dv").sum().cast(pl.Float32))
    del r
    # per (hand, pair) within the bucket (all joins are within a hand, so bucket-wise processing is exact)
    self_ = ct.filter(pl.col("pid_j") == pl.col("pid_k")).select("hand_id", pid=pl.col("pid_k"), c_self=pl.col("c"))
    x = ct.filter(pl.col("pid_j") != pl.col("pid_k"))
    oth = x.group_by("hand_id", "pid_k").agg(c_oth_sum=pl.col("c").sum(), n_oth=pl.len().cast(pl.Int8))
    ab = x.filter(pl.col("pid_j") < pl.col("pid_k")).select("hand_id", "phase", pid_a=pl.col("pid_j"), pid_b=pl.col("pid_k"), c_ab=pl.col("c"))
    ba = x.filter(pl.col("pid_j") > pl.col("pid_k")).select("hand_id", pid_a=pl.col("pid_k"), pid_b=pl.col("pid_j"), c_ba=pl.col("c"))
    h = ab.join(ba, on=["hand_id", "pid_a", "pid_b"], how="full", coalesce=True).with_columns(pl.col("c_ab").fill_null(0.0), pl.col("c_ba").fill_null(0.0))
    h = h.join(self_.rename({"pid": "pid_a", "c_self": "c_aa"}), on=["hand_id", "pid_a"], how="left").join(self_.rename({"pid": "pid_b", "c_self": "c_bb"}), on=["hand_id", "pid_b"], how="left")
    h = h.join(oth.rename({"pid_k": "pid_a", "c_oth_sum": "oa_sum", "n_oth": "oa_n"}), on=["hand_id", "pid_a"], how="left").join(oth.rename({"pid_k": "pid_b", "c_oth_sum": "ob_sum", "n_oth": "ob_n"}), on=["hand_id", "pid_b"], how="left")
    h = h.with_columns([pl.col(c).fill_null(0.0) for c in ("c_aa", "c_bb", "oa_sum", "ob_sum")] + [pl.col(c).fill_null(1) for c in ("oa_n", "ob_n")])
    h = h.with_columns(mutual=pl.col("c_ab") + pl.col("c_ba"), selfharm=pl.col("c_aa") + pl.col("c_bb"),
                       mi_a=pl.col("c_ba") - (pl.col("oa_sum") - pl.col("c_ba")) / pl.max_horizontal(pl.col("oa_n") - 1, 1),
                       mi_b=pl.col("c_ab") - (pl.col("ob_sum") - pl.col("c_ab")) / pl.max_horizontal(pl.col("ob_n") - 1, 1))
    h = h.with_columns(ti=pl.col("mutual") + pl.col("selfharm"), mi=pl.col("mi_a") + pl.col("mi_b"))
    h = h.with_columns([pl.col(c).cast(pl.Float32) for c in ("c_ab", "c_ba", "c_aa", "c_bb", "oa_sum", "ob_sum", "mutual", "selfharm", "mi_a", "mi_b", "ti", "mi")])
    parts.append(h); del ct, x, ab, ba, h
    print(f"bucket {b} {time.time()-t:.0f}s", flush=True)
h = pl.concat(parts); del parts
h.write_parquet(WORK / "ct_hand.parquet"); print("hand-pair table", h.shape, f"{time.time()-t:.0f}s", flush=True)
del h
hs = subsample(pl.scan_parquet(WORK / "ct_hand.parquet"))
for phase in ("development", "evaluation"):
    g = hs.filter(pl.col("phase") == phase).group_by("pid_a", "pid_b").agg(
        n=pl.len(), ct_mutual_m=pl.col("mutual").mean(), ct_mutual_max=pl.col("mutual").max(), ct_mutual_top3=pl.col("mutual").top_k(3).mean(),
        ct_mutual_pos_r=(pl.col("mutual") > 0).mean(), ct_self_m=pl.col("selfharm").mean(), ct_self_min=pl.col("selfharm").min(), ct_self_bot3=pl.col("selfharm").bottom_k(3).mean(),
        ct_ti_m=pl.col("ti").mean(), ct_ti_top3=pl.col("ti").top_k(3).mean(), ct_mi_m=pl.col("mi").mean(), ct_mi_max=pl.col("mi").max(), ct_mi_top3=pl.col("mi").top_k(3).mean(),
        ct_mi_a_m=pl.col("mi_a").mean(), ct_mi_b_m=pl.col("mi_b").mean(), ct_mi_min_m=pl.min_horizontal(pl.col("mi_a").mean(), pl.col("mi_b").mean()),
        ct_cab_m=pl.col("c_ab").mean(), ct_cba_m=pl.col("c_ba").mean(), ct_c_dir_max=pl.max_horizontal(pl.col("c_ab").mean(), pl.col("c_ba").mean()),
        ct_oth_a_m=((pl.col("oa_sum") - pl.col("c_ba")) / pl.max_horizontal(pl.col("oa_n") - 1, 1)).mean(),
        ct_oth_b_m=((pl.col("ob_sum") - pl.col("c_ab")) / pl.max_horizontal(pl.col("ob_n") - 1, 1)).mean(),
    ).filter(pl.col("n") >= MIN_SHARED * FRAC * 0.5).drop("n").sort("pid_a", "pid_b").collect()
    sfx = SUFFIX if phase == "development" else ""
    g.write_parquet(WORK / f"ct_{phase}{sfx}.parquet"); print(phase, g.shape, f"{time.time()-t:.0f}s", flush=True)
    if FRAC < 1.0: break
