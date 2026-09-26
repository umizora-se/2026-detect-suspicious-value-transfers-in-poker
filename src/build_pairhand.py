"""Step 1: build the pair x hand intermediate table.

For every hand and every unordered pair (a, b) of the six seated players we
compute seat-level outcomes, action-level behaviour of a and b (overall, when
facing the partner, when facing other opponents), heads-up flags and the
reaction of the other players to a's / b's aggression.

Output: work/pairhand/part_XX.parquet (one file per chunk of tables),
column `pid_a` < `pid_b` are integer player codes; `players` map is saved to
work/players_map.parquet.
"""
import os
import sys, time
import numpy as np
import polars as pl
from config import DATA, WORK

RANK = {r: i for i, r in enumerate("23456789TJQKA", 2)}
# per-action counterfactual-policy deviations (policy.py); summed per player and per opponent below
POL_COLS = ["surprise", "surp_fold", "surp_call", "surp_aggr", "dev_passive", "dev_fold"]
# preflop / postflop split of the same deviations (POL_STREET=1): soft play and chip dumping are decisions
# made on the board, isolation is a preflop pattern, and the per-hand sums mix the two
POL_STREET = os.environ.get("POL_STREET", "0") == "1"   # preflop/postflop split hurt: train_pair AP_all 0.7267 -> 0.7107 (2026-09-13)
POL_SPLIT = ([c + "_pre" for c in POL_COLS] + [c + "_post" for c in POL_COLS]) if POL_STREET else []
POL_ALL = POL_COLS + POL_SPLIT


def chen_table():
    rows = []
    for c1 in RANK:
        for c2 in RANK:
            for suited in (0, 1):
                r1, r2 = RANK[c1], RANK[c2]
                hi, lo = max(r1, r2), min(r1, r2)
                base = {14: 10, 13: 8, 12: 7, 11: 6}.get(hi, hi / 2)
                if r1 == r2:
                    s = max(5, base * 2)
                else:
                    s = base + (2 if suited else 0)
                    gap = hi - lo - 1
                    s -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
                    if gap <= 1 and hi < 12:
                        s += 1
                rows.append((c1, c2, suited, float(s)))
    return pl.DataFrame(rows, schema=["r1", "r2", "suited", "chen"], orient="row")


def load():
    hands = pl.read_parquet(DATA / "hands.parquet").select(
        "hand_id", "table_id", "phase", "started_at", "big_blind", "final_pot", "players_at_showdown"
    )
    seats = pl.read_parquet(DATA / "seats.parquet")
    actions = pl.read_parquet(DATA / "actions.parquet")
    players = seats.select("player_id").unique().sort("player_id").with_row_index("pid")
    players.write_parquet(WORK / "players_map.parquet")
    tables = hands.select("table_id").unique().sort("table_id").with_row_index("tid")
    hands = hands.join(tables, on="table_id")
    seats = (
        seats.join(players, on="player_id")
        .with_columns(
            r1=pl.col("hole_card_1").str.slice(0, 1),
            r2=pl.col("hole_card_2").str.slice(0, 1),
            suited=(pl.col("hole_card_1").str.slice(1, 1) == pl.col("hole_card_2").str.slice(1, 1)).cast(pl.Int8),
        )
        .join(chen_table(), on=["r1", "r2", "suited"], how="left")
        .drop("r1", "r2", "suited", "hole_card_1", "hole_card_2", "player_id")
    )
    actions = actions.join(players, on="player_id").drop("player_id")
    pol = WORK / "action_policy.parquet"
    if pol.exists():
        actions = actions.join(pl.read_parquet(pol).select(POL_COLS + ["hand_id", "action_no"]),
                               on=["hand_id", "action_no"], how="left").with_columns(
            [pl.col(c).fill_null(0.0).cast(pl.Float32) for c in POL_COLS])
        print("policy deviation columns joined", flush=True)
    else:
        actions = actions.with_columns([pl.lit(0.0, pl.Float32).alias(c) for c in POL_COLS])
    if POL_STREET:
        post = (pl.col("street") != "preflop").cast(pl.Float32)
        actions = actions.with_columns([(pl.col(c) * (1 - post)).alias(c + "_pre") for c in POL_COLS]
                                       + [(pl.col(c) * post).alias(c + "_post") for c in POL_COLS])
    return hands, seats, actions, tables


def per_hand_player_action_tables(act: pl.DataFrame, seats_bb: pl.DataFrame):
    """act: actions of a chunk of hands. Returns T1 (hand,pid), T2 (hand,pid,vs), T3 (hand,vs)."""
    act = act.sort("hand_id", "action_no")
    aggr = pl.col("action").is_in(["bet", "raise"]) | ((pl.col("action") == "all_in") & (pl.col("amount") > pl.col("to_call")))
    act = (
        act.with_columns(aggr=aggr)
        .with_columns(la=pl.when(pl.col("aggr")).then(pl.col("pid")).otherwise(None))
        .with_columns(la=pl.col("la").forward_fill().over("hand_id"))
        .with_columns(last_aggr=pl.col("la").shift(1).over("hand_id"))
        .drop("la")
        .join(seats_bb, on=["hand_id", "pid"], how="left")
    )
    act = act.with_columns(prior_aggr=(pl.col("aggr").cast(pl.Int8).cum_sum().over(["hand_id", "pid"]) - pl.col("aggr").cast(pl.Int8)))
    facing = (pl.col("to_call") > 0) & pl.col("last_aggr").is_not_null() & (pl.col("last_aggr") != pl.col("pid"))
    hu = pl.col("players_active") == 2
    multi = pl.col("players_active") >= 3
    is_fold = pl.col("action") == "fold"
    is_call = pl.col("action") == "call"
    is_check = pl.col("action") == "check"
    is_allin = pl.col("action") == "all_in"
    strong = pl.col("chen") >= 8
    weak = pl.col("chen") <= 2
    amt_bb = pl.col("amount") / pl.col("big_blind")
    act = act.with_columns(
        facing=facing,
        n_fold=is_fold.cast(pl.Int8), n_call=is_call.cast(pl.Int8), n_raise=pl.col("aggr").cast(pl.Int8),
        n_check=is_check.cast(pl.Int8), n_allin=is_allin.cast(pl.Int8),
        f_fold=(facing & is_fold).cast(pl.Int8), f_call=(facing & is_call).cast(pl.Int8),
        f_raise=(facing & pl.col("aggr")).cast(pl.Int8), f_allin=(facing & is_allin).cast(pl.Int8),
        f_strong_fold=(facing & is_fold & strong).cast(pl.Int8), f_weak_call=(facing & is_call & weak).cast(pl.Int8),
        f_weak_aggr=(facing & (pl.col("aggr") | is_allin) & weak).cast(pl.Int8),
        f_raise_multi=(facing & pl.col("aggr") & multi).cast(pl.Int8),
        f_call_hu=(facing & is_call & hu).cast(pl.Int8), f_fold_hu=(facing & is_fold & hu).cast(pl.Int8),
        f_tocall_bb=pl.when(facing).then(pl.col("to_call") / pl.col("big_blind")).otherwise(0.0),
        f_call_amt_bb=pl.when(facing & is_call).then(amt_bb).otherwise(0.0),
        aggr_multi=(pl.col("aggr") & multi).cast(pl.Int8),
        hu_act=hu.cast(pl.Int8), hu_check=(hu & is_check).cast(pl.Int8), hu_aggr=(hu & pl.col("aggr")).cast(pl.Int8),
        hu_call=(hu & is_call).cast(pl.Int8), hu_fold=(hu & is_fold).cast(pl.Int8), hu_allin=(hu & is_allin).cast(pl.Int8),
        amt_bb=amt_bb, aggr_amt_bb=pl.when(pl.col("aggr")).then(amt_bb).otherwise(0.0),
        aggr_pot_ratio=pl.when(pl.col("aggr")).then(pl.col("amount") / pl.max_horizontal(pl.col("pot_before"), 1)).otherwise(0.0),
        weak_aggr=((pl.col("aggr") | is_allin) & weak).cast(pl.Int8),
        pre_raise=((pl.col("street") == "preflop") & pl.col("aggr")).cast(pl.Int8),
        pre_call=((pl.col("street") == "preflop") & is_call).cast(pl.Int8),
        fold_no=pl.when(is_fold).then(pl.col("action_no")).otherwise(None),
        limp_no=pl.when((pl.col("street") == "preflop") & is_call & pl.col("last_aggr").is_null()).then(pl.col("action_no")).otherwise(None),
        aggr_no=pl.when(pl.col("aggr")).then(pl.col("action_no")).otherwise(None),
        aggr_active=pl.when(pl.col("aggr")).then(pl.col("players_active")).otherwise(None),
        aggr_pre=(pl.col("aggr") & (pl.col("street") == "preflop")).cast(pl.Int8),
        f_fold_post=(facing & is_fold & (pl.col("street") != "preflop")).cast(pl.Int8),
        f_call_post=(facing & is_call & (pl.col("street") != "preflop")).cast(pl.Int8),
        f_raise_post=(facing & pl.col("aggr") & (pl.col("street") != "preflop")).cast(pl.Int8),
        f_fold_river=(facing & is_fold & (pl.col("street") == "river")).cast(pl.Int8),
        f_call_river=(facing & is_call & (pl.col("street") == "river")).cast(pl.Int8),
        hu_no=pl.when(hu).then(pl.col("action_no")).otherwise(None),
        hu_pot=pl.when(hu).then(pl.col("pot_before") / pl.col("big_blind")).otherwise(None),
        aggr_post=(pl.col("aggr") & (pl.col("street") != "preflop")).cast(pl.Int8),
        aggr_river=(pl.col("aggr") & (pl.col("street") == "river")).cast(pl.Int8),
        f_fold_after_aggr=(facing & is_fold & (pl.col("prior_aggr") > 0)).cast(pl.Int8),
        f_raise_pre_multi=(facing & pl.col("aggr") & (pl.col("street") == "preflop") & multi).cast(pl.Int8),
        f_fold_pre=(facing & is_fold & (pl.col("street") == "preflop")).cast(pl.Int8),
        pre_weak_raise=(pl.col("aggr") & (pl.col("street") == "preflop") & (pl.col("chen") <= 3)).cast(pl.Int8),
        pre_raise_any=(pl.col("aggr") & (pl.col("street") == "preflop")).cast(pl.Int8),
    )
    t1_cols = ["n_fold", "n_call", "n_raise", "n_check", "n_allin", "facing", "f_fold", "f_call", "f_raise", "f_allin",
               "f_strong_fold", "f_weak_call", "f_weak_aggr", "aggr_multi", "hu_act", "hu_check", "hu_aggr", "hu_call",
               "hu_fold", "hu_allin", "aggr_amt_bb", "aggr_pot_ratio", "weak_aggr", "pre_raise", "pre_call",
               "f_fold_after_aggr", "pre_weak_raise", "f_raise_pre_multi"] + POL_ALL
    T1 = act.group_by("hand_id", "pid").agg(
        [pl.col(c).sum().cast(pl.Float32).alias(c) for c in t1_cols]
        + [pl.col(c).max().cast(pl.Float32).alias("mx_" + c) for c in POL_COLS]
        + [(pl.col("surprise").arg_max() / pl.max_horizontal(pl.len() - 1, 1)).cast(pl.Float32).alias("mx_surprise_pos"),
           pl.col("street").gather(pl.col("surprise").arg_max()).first().replace_strict({"preflop": 0, "flop": 1, "turn": 2, "river": 3}, default=0).cast(pl.Float32).alias("mx_surprise_street"),
           (pl.col("surprise") * pl.col("facing").cast(pl.Float32)).max().cast(pl.Float32).alias("mx_surprise_facing")]
        + [pl.len().cast(pl.Float32).alias("n_act"), pl.col("amt_bb").max().cast(pl.Float32).alias("max_amt_bb"),
           pl.col("fold_no").min().alias("fold_no"), pl.col("limp_no").min().alias("limp_no"),
           pl.col("aggr_no").min().alias("first_aggr_no"), pl.col("aggr_active").drop_nulls().first().alias("first_aggr_active"),
           pl.col("aggr_pre").sum().cast(pl.Float32).alias("aggr_pre"), pl.col("aggr_post").sum().cast(pl.Float32).alias("aggr_post"),
           pl.col("aggr_river").sum().cast(pl.Float32).alias("aggr_river")]
    )
    T0 = act.group_by("hand_id").agg(hu_start_no=pl.col("hu_no").min(), hu_pot_start=pl.col("hu_pot").min().cast(pl.Float32),
                                     n_hand_actions=pl.len().cast(pl.Float32), n_pre_raises=pl.col("pre_raise_any").sum().cast(pl.Float32),
                                     n_raisers=pl.col("pid").filter(pl.col("aggr")).n_unique().cast(pl.Float32))
    t2_cols = ["f_fold", "f_call", "f_raise", "f_allin", "f_strong_fold", "f_weak_call", "f_weak_aggr", "f_raise_multi",
               "f_call_hu", "f_fold_hu", "f_tocall_bb", "f_call_amt_bb", "f_fold_post", "f_call_post", "f_raise_post",
               "f_fold_river", "f_call_river", "f_fold_after_aggr", "f_raise_pre_multi", "f_fold_pre"] + POL_ALL
    T2 = (
        act.filter(pl.col("facing"))
        .group_by("hand_id", "pid", "last_aggr")
        .agg([pl.col(c).sum().cast(pl.Float32).alias("v_" + c) for c in t2_cols] + [pl.len().cast(pl.Float32).alias("v_n")])
        .rename({"last_aggr": "vs"})
    )
    # reaction of everybody to an aggressor (folds / calls facing that aggressor)
    T3 = (
        act.filter(pl.col("facing"))
        .group_by("hand_id", "last_aggr")
        .agg(o_fold=pl.col("f_fold").sum().cast(pl.Float32), o_call=pl.col("f_call").sum().cast(pl.Float32),
             o_raise=pl.col("f_raise").sum().cast(pl.Float32), o_n=pl.len().cast(pl.Float32))
        .rename({"last_aggr": "vs"})
    )
    # T5: each player's policy deviation on actions taken while a given opponent is still in the hand.
    # The facing-partner split only covers decisions answering the partner's aggression; this covers
    # every decision taken with the partner still live (check-downs, limps, multiway pots).
    foldno = act.filter(is_fold).group_by("hand_id", "seat_no").agg(opp_fold_no=pl.col("action_no").min())
    opp = seats_bb.select("hand_id", pl.col("seat_no").alias("alive_seat"))
    X = (act.select(["hand_id", "action_no", "pid", "seat_no"] + POL_ALL)
         .join(opp, on="hand_id")
         .filter(pl.col("alive_seat") != pl.col("seat_no"))
         .join(foldno.rename({"seat_no": "alive_seat"}), on=["hand_id", "alive_seat"], how="left")
         .filter(pl.col("opp_fold_no").is_null() | (pl.col("opp_fold_no") > pl.col("action_no"))))
    T5 = X.group_by("hand_id", "pid", "alive_seat").agg(
        [pl.col(c).sum().cast(pl.Float32).alias("al_" + c) for c in POL_ALL] + [pl.len().cast(pl.Float32).alias("al_n")])
    # T6: same, split by whether the opponent had already acted before this decision on this street,
    # and by whether the pot was already large. Coordination that needs to see the partner's move
    # first, or that only fires in big pots, lands in different cells from ordinary play.
    first_act = act.group_by("hand_id", "street", "seat_no").agg(opp_first=pl.col("action_no").min())
    big = pl.col("pot_before") / pl.col("big_blind") >= 25
    X2 = (X.join(act.select("hand_id", "action_no", "street", "pot_before", "big_blind"), on=["hand_id", "action_no"])
          .join(first_act.rename({"seat_no": "alive_seat", "opp_first": "opp_first_no"}), on=["hand_id", "street", "alive_seat"], how="left")
          .with_columns(after=(pl.col("opp_first_no") < pl.col("action_no")).fill_null(False).cast(pl.Int8),
                        bigpot=big.cast(pl.Int8)))
    T6 = X2.group_by("hand_id", "pid", "alive_seat").agg(
        [(pl.col(c) * pl.col("after")).sum().cast(pl.Float32).alias("af_" + c) for c in POL_COLS]
        + [(pl.col(c) * pl.col("bigpot")).sum().cast(pl.Float32).alias("bp_" + c) for c in POL_COLS]
        + [pl.col("after").sum().cast(pl.Float32).alias("af_n"), pl.col("bigpot").sum().cast(pl.Float32).alias("bp_n")])
    return T1, T2, T3, T0, T5.join(T6, on=["hand_id", "pid", "alive_seat"], how="left")


def build_chunk(hands, seats, actions, tids, strength=None):
    h = hands.filter(pl.col("tid").is_in(tids))
    hid = h.select("hand_id")
    s = seats.join(hid, on="hand_id").join(h.select("hand_id", "big_blind"), on="hand_id")
    a = actions.join(hid, on="hand_id")
    T1, T2, T3, T0, T5 = per_hand_player_action_tables(a, s.select("hand_id", "pid", "chen", "big_blind", "seat_no"))
    s = s.join(T1.select("hand_id", "pid", "fold_no"), on=["hand_id", "pid"], how="left")
    if strength is not None:
        s = s.join(strength, on=["hand_id", "pid"], how="left")
    else:
        s = s.with_columns(hr=pl.lit(None, pl.Int16), rank_pos=pl.lit(None, pl.Int8), is_best=pl.lit(None, pl.Int8), board_n=pl.lit(0, pl.Int8))
    # survivor rank: non-folded players first, then latest folders
    s = s.with_columns(
        surv=pl.when(pl.col("folded").not_()).then(pl.lit(10_000)).otherwise(pl.col("fold_no").fill_null(-1)),
    ).with_columns(
        surv_rank=pl.col("surv").rank(method="min", descending=True).over("hand_id"),
        n_nonfold=(pl.col("folded").not_()).sum().over("hand_id"),
    )
    bb = pl.col("big_blind")
    s = s.with_columns(
        net_bb=(pl.col("net_chips") / bb).cast(pl.Float32),
        contrib_bb=(pl.col("total_contribution") / bb).cast(pl.Float32),
        stack_bb=(pl.col("starting_stack") / bb).cast(pl.Float32),
        vpip=(pl.col("total_contribution") > 0).cast(pl.Float32),
        folded=pl.col("folded").cast(pl.Float32),
        sd=pl.col("went_to_showdown").cast(pl.Float32),
        won=(pl.col("won_share") > 0).cast(pl.Float32),
        chen=pl.col("chen").cast(pl.Float32),
        surv_rank=pl.col("surv_rank").cast(pl.Int8), n_nonfold=pl.col("n_nonfold").cast(pl.Int8),
        hr=pl.col("hr").cast(pl.Float32), is_best=pl.col("is_best").cast(pl.Float32), rank_pos=pl.col("rank_pos").cast(pl.Float32),
        board_n=pl.col("board_n").cast(pl.Int8),
    ).select("hand_id", "pid", "seat_no", "net_bb", "contrib_bb", "stack_bb", "vpip", "folded", "sd", "won", "chen",
             "surv_rank", "n_nonfold", "hr", "is_best", "rank_pos", "board_n")
    seat_cols = [c for c in s.columns if c not in ("hand_id", "pid", "n_nonfold", "board_n")]
    sa = s.rename({c: c + "_a" for c in seat_cols}).rename({"pid": "pid_a"})
    sb = s.drop("n_nonfold", "board_n").rename({c: c + "_b" for c in seat_cols}).rename({"pid": "pid_b"})
    ph = sa.join(sb, on="hand_id").filter(pl.col("pid_a") < pl.col("pid_b"))
    # action totals for a and b
    t1c = [c for c in T1.columns if c not in ("hand_id", "pid", "fold_no")]
    ph = ph.join(T1.drop("fold_no").rename({c: c + "_a" for c in t1c}).rename({"pid": "pid_a"}), on=["hand_id", "pid_a"], how="left")
    ph = ph.join(T1.drop("fold_no").rename({c: c + "_b" for c in t1c}).rename({"pid": "pid_b"}), on=["hand_id", "pid_b"], how="left")
    # a facing b, b facing a
    t2c = [c for c in T2.columns if c.startswith("v_")]
    ph = ph.join(T2.rename({c: c + "_ab" for c in t2c}).rename({"pid": "pid_a", "vs": "pid_b"}), on=["hand_id", "pid_a", "pid_b"], how="left")
    ph = ph.join(T2.rename({c: c + "_ba" for c in t2c}).rename({"pid": "pid_b", "vs": "pid_a"}), on=["hand_id", "pid_a", "pid_b"], how="left")
    # others' reaction to a's / b's aggression (exclude the partner's own reaction)
    t3c = ["o_fold", "o_call", "o_raise", "o_n"]
    ph = ph.join(T3.rename({c: c + "_a" for c in t3c}).rename({"vs": "pid_a"}), on=["hand_id", "pid_a"], how="left")
    ph = ph.join(T3.rename({c: c + "_b" for c in t3c}).rename({"vs": "pid_b"}), on=["hand_id", "pid_b"], how="left")
    t5c = [c for c in T5.columns if c not in ("hand_id", "pid", "alive_seat")]
    ph = ph.join(T5.rename({**{c: c + "_ab" for c in t5c}, "pid": "pid_a", "alive_seat": "seat_no_b"}),
                 on=["hand_id", "pid_a", "seat_no_b"], how="left")
    ph = ph.join(T5.rename({**{c: c + "_ba" for c in t5c}, "pid": "pid_b", "alive_seat": "seat_no_a"}),
                 on=["hand_id", "pid_b", "seat_no_a"], how="left")
    ph = ph.join(T0, on="hand_id", how="left")
    ph = ph.with_columns(
        iso_over_limp_a=((pl.col("limp_no_b") < pl.col("first_aggr_no_a")) & (pl.col("first_aggr_active_a") >= 3)).fill_null(False).cast(pl.Float32),
        iso_over_limp_b=((pl.col("limp_no_a") < pl.col("first_aggr_no_b")) & (pl.col("first_aggr_active_b") >= 3)).fill_null(False).cast(pl.Float32),
        a_first_aggr=(pl.col("first_aggr_no_a") < pl.col("first_aggr_no_b").fill_null(9999)).fill_null(False).cast(pl.Float32),
        b_first_aggr=(pl.col("first_aggr_no_b") < pl.col("first_aggr_no_a").fill_null(9999)).fill_null(False).cast(pl.Float32),
        hu_reached=pl.col("hu_start_no").is_not_null().cast(pl.Float32),
        hr_gap=(pl.col("hr_a") - pl.col("hr_b")).fill_null(0.0).cast(pl.Float32),
        has_board=(pl.col("board_n") >= 3).cast(pl.Float32),
    ).drop("limp_no_a", "limp_no_b", "first_aggr_no_a", "first_aggr_no_b", "first_aggr_active_a", "first_aggr_active_b", "hu_start_no")
    ph = ph.fill_null(strategy="zero")
    ph = ph.with_columns(
        o_fold_a=pl.col("o_fold_a") - pl.col("v_f_fold_ba"), o_fold_b=pl.col("o_fold_b") - pl.col("v_f_fold_ab"),
        o_call_a=pl.col("o_call_a") - pl.col("v_f_call_ba"), o_call_b=pl.col("o_call_b") - pl.col("v_f_call_ab"),
        o_n_a=pl.col("o_n_a") - pl.col("v_n_ba"), o_n_b=pl.col("o_n_b") - pl.col("v_n_ab"),
    )
    # derived pair-hand flags
    ph = ph.with_columns(
        t_ab=pl.min_horizontal(pl.max_horizontal(-pl.col("net_bb_a"), 0.0), pl.max_horizontal(pl.col("net_bb_b"), 0.0)).cast(pl.Float32),
        t_ba=pl.min_horizontal(pl.max_horizontal(-pl.col("net_bb_b"), 0.0), pl.max_horizontal(pl.col("net_bb_a"), 0.0)).cast(pl.Float32),
        both_vpip=(pl.col("vpip_a") * pl.col("vpip_b")).cast(pl.Float32),
        both_sd=(pl.col("sd_a") * pl.col("sd_b")).cast(pl.Float32),
        one_fold=(pl.col("folded_a") != pl.col("folded_b")).cast(pl.Float32),
        hu_ab=((pl.col("surv_rank_a") <= 2) & (pl.col("surv_rank_b") <= 2) & (pl.col("n_nonfold") <= 2)).cast(pl.Float32),
        both_aggr=((pl.col("n_raise_a") > 0) & (pl.col("n_raise_b") > 0)).cast(pl.Float32),
        both_aggr_multi=((pl.col("aggr_multi_a") > 0) & (pl.col("aggr_multi_b") > 0)).cast(pl.Float32),
        gap_bb=(pl.col("contrib_bb_a") - pl.col("contrib_bb_b")).abs().cast(pl.Float32),
        seat_dist=((pl.col("seat_no_a") - pl.col("seat_no_b")).abs()).cast(pl.Int8),
        a_fold_best=(pl.col("folded_a") * pl.col("is_best_a") * (1 - pl.col("folded_b"))).cast(pl.Float32),
        b_fold_best=(pl.col("folded_b") * pl.col("is_best_b") * (1 - pl.col("folded_a"))).cast(pl.Float32),
        a_fold_better=((pl.col("folded_a") > 0) & (pl.col("folded_b") == 0) & (pl.col("hr_a") > 0) & (pl.col("hr_a") < pl.col("hr_b"))).cast(pl.Float32),
        b_fold_better=((pl.col("folded_b") > 0) & (pl.col("folded_a") == 0) & (pl.col("hr_b") > 0) & (pl.col("hr_b") < pl.col("hr_a"))).cast(pl.Float32),
        a_best=pl.col("is_best_a"), b_best=pl.col("is_best_b"),
    ).with_columns(
        checkdown=(pl.col("hu_ab") * ((pl.col("hu_aggr_a") + pl.col("hu_aggr_b")) == 0).cast(pl.Float32) * ((pl.col("hu_act_a") + pl.col("hu_act_b")) > 0).cast(pl.Float32)),
        iso_then_hu=(pl.col("hu_ab") * ((pl.col("o_fold_a") + pl.col("o_fold_b")) > 0).cast(pl.Float32) * ((pl.col("aggr_multi_a") + pl.col("aggr_multi_b")) > 0).cast(pl.Float32)),
        hu_fold_best=(pl.col("hu_ab") * pl.max_horizontal(pl.col("a_fold_best"), pl.col("b_fold_best"))),
    ).drop("seat_no_a", "seat_no_b", "surv_rank_a", "surv_rank_b", "n_nonfold", "rank_pos_a", "rank_pos_b")
    ph = ph.join(h.select("hand_id", "tid", "phase", "started_at", pl.col("big_blind").cast(pl.Int16),
                          (pl.col("final_pot") / pl.col("big_blind")).cast(pl.Float32).alias("pot_bb"),
                          pl.col("players_at_showdown").cast(pl.Int8)), on="hand_id")
    return ph


def main(n_chunks=8, only_first=False):
    t0 = time.time()
    hands, seats, actions, tables = load()
    strength = pl.read_parquet(WORK / "seat_strength.parquet") if (WORK / "seat_strength.parquet").exists() else None
    print("loaded", time.time() - t0, "strength:", strength is not None, flush=True)
    out = WORK / "pairhand"; out.mkdir(exist_ok=True)
    tids = tables["tid"].to_list()
    chunks = np.array_split(np.array(tids), n_chunks)
    for i, ch in enumerate(chunks):
        ph = build_chunk(hands, seats, actions, ch.tolist(), strength)
        ph.write_parquet(out / f"part_{i:02d}.parquet")
        print(f"chunk {i} tables={len(ch)} rows={ph.height} cols={ph.width} t={time.time()-t0:.0f}s", flush=True)
        if only_first:
            return ph
    print("done", time.time() - t0)


if __name__ == "__main__":
    main(only_first=("--test" in sys.argv))
