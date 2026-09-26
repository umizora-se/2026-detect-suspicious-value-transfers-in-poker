"""Counterfactual policy model: how surprising is each observed action?

The disclosed rule is that every planted evidence hand contains a
"behavior-specific action" — an action that is abnormal for the situation.
Our current features approximate that with fixed thresholds (Chen <= 2 call,
Chen >= 8 fold). This module replaces them with a learned baseline:

  stage 1 (--strength): treys hand rank of all six seats at the board visible
      on each street a decision was taken on -> work/street_strength.parquet
  stage 2 (--policy): multiclass model P(action | situation, own strength)
      trained on ordinary hands (hands of development positive pairs excluded),
      giving per-action surprise = -log P(observed) -> work/action_policy.parquet
  stage 3 (--agg): aggregate surprise / mismatch per (pair, hand) and per pair,
      split by whether the partner is the aggressor or in the pot
      -> work/polhand_{phase}.parquet, work/polpair_{phase}{suffix}.parquet

Nothing here looks at the partner when predicting the baseline, so a large
surprise concentrated on partner-facing decisions is evidence of coordination.
"""
import sys, os, time, glob
from multiprocessing import Pool
import numpy as np
import pandas as pd
import polars as pl
from config import DATA, WORK, N_JOBS, SEED

STREETS = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}
ACTS = {"fold": 0, "check": 1, "call": 2, "bet": 3, "raise": 3, "all_in": 4}
_ev = None


def _init():
    global _ev
    from treys import Evaluator
    _ev = Evaluator()


def _eval_chunk(args):
    from treys import Card
    boards, c1, c2 = args
    out = np.empty(len(boards), dtype=np.int16)
    cache = {}
    for i, (b, a, d) in enumerate(zip(boards, c1, c2)):
        cb = cache.get(b)
        if cb is None:
            cb = [Card.new(x) for x in b.split()]
            cache[b] = cb
        out[i] = _ev.evaluate(cb, [Card.new(a), Card.new(d)])
    return out


def strength():
    """Hand rank of every seat at the flop / turn / river board (only for hands that reached them)."""
    t = time.time()
    hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "board_cards"]).with_columns(
        board_cards=pl.col("board_cards").fill_null(""))
    hands = hands.with_columns(board_n=pl.when(pl.col("board_cards") == "").then(0)
                               .otherwise(pl.col("board_cards").str.split(" ").list.len()).cast(pl.Int8))
    players = pl.read_parquet(WORK / "players_map.parquet")
    seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "hole_card_1", "hole_card_2"]) \
        .join(players, on="player_id").drop("player_id").join(hands, on="hand_id")
    frames = []
    for n in (3, 4, 5):
        s = seats.filter(pl.col("board_n") >= n)
        if s.height == 0:
            continue
        board = s["board_cards"].str.splitn(" ", 5).struct.unnest()
        b = pl.concat_str([board[f"field_{i}"] for i in range(n)], separator=" ")
        s = s.with_columns(board=b)
        rows = (s["board"].to_list(), s["hole_card_1"].to_list(), s["hole_card_2"].to_list())
        k = max(1, len(rows[0]) // (N_JOBS * 4))
        chunks = [(rows[0][i:i + k], rows[1][i:i + k], rows[2][i:i + k]) for i in range(0, len(rows[0]), k)]
        with Pool(N_JOBS, initializer=_init) as p:
            hr = np.concatenate(p.map(_eval_chunk, chunks))
        f = s.select("hand_id", "pid").with_columns(street_n=pl.lit(n, pl.Int8), hr=pl.Series(hr))
        f = f.with_columns(rank_pos=(pl.col("hr").rank(method="min").over("hand_id") - 1).cast(pl.Int8))
        frames.append(f)
        print(f"street {n}: {s.height} seats {time.time()-t:.0f}s", flush=True)
    out = pl.concat(frames).with_columns(is_best=(pl.col("rank_pos") == 0).cast(pl.Int8))
    out.write_parquet(WORK / "street_strength.parquet")
    print("strength done", out.shape, f"{time.time()-t:.0f}s")


RANK = {r: i for i, r in enumerate("23456789TJQKA", 2)}


def chen_col(c1: str, c2: str):
    r1 = pl.col(c1).str.slice(0, 1).replace_strict(RANK, return_dtype=pl.Int8)
    r2 = pl.col(c2).str.slice(0, 1).replace_strict(RANK, return_dtype=pl.Int8)
    hi = pl.max_horizontal(r1, r2); lo = pl.min_horizontal(r1, r2)
    base = pl.when(hi == 14).then(10.0).when(hi == 13).then(8.0).when(hi == 12).then(7.0).when(hi == 11).then(6.0).otherwise(hi / 2)
    gap = hi - lo - 1
    pen = pl.when(gap == 0).then(0).when(gap == 1).then(1).when(gap == 2).then(2).when(gap == 3).then(4).otherwise(5)
    suited = (pl.col(c1).str.slice(1, 1) == pl.col(c2).str.slice(1, 1)).cast(pl.Float32)
    return pl.when(r1 == r2).then(pl.max_horizontal(base * 2, pl.lit(5.0))) \
        .otherwise(base + 2 * suited - pen + ((gap <= 1) & (hi < 12)).cast(pl.Float32))


# amount / amount_to are post-action quantities and reveal the label, so they are excluded.
PER_STREET = os.environ.get("POLICY_PER_STREET", "1") == "1"
FEATS = ["street_n", "players_active", "pot_bb", "to_call_bb", "stack_bb", "pot_odds", "rel_pos", "n_raises_before",
         "my_raises_before", "chen", "hr_pct", "rank_pos", "is_best", "facing",
         "board_n", "n_active_start", "street_actions_before", "is_blind",
         # standing among the players who are still in the hand, not among all six dealt hands
         "rank_live", "n_live", "is_best_live", "beat_frac"]


def action_table():
    """One row per action with the situation as seen by the acting player (no partner information)."""
    t = time.time()
    hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "big_blind", "board_cards", "button_seat", "phase"]).with_columns(
        board_cards=pl.col("board_cards").fill_null(""))
    hands = hands.with_columns(board_n=pl.when(pl.col("board_cards") == "").then(0)
                               .otherwise(pl.col("board_cards").str.split(" ").list.len()).cast(pl.Int8)).drop("board_cards")
    players = pl.read_parquet(WORK / "players_map.parquet")
    seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "seat_no", "hole_card_1", "hole_card_2"]) \
        .join(players, on="player_id").drop("player_id")
    seats = seats.with_columns(chen=chen_col("hole_card_1", "hole_card_2").cast(pl.Float32)).drop("hole_card_1", "hole_card_2")
    act = pl.read_parquet(DATA / "actions.parquet").join(players, on="player_id").drop("player_id")
    act = act.join(hands, on="hand_id").join(seats, on=["hand_id", "pid"])
    st = pl.read_parquet(WORK / "street_strength.parquet")
    act = act.with_columns(street_n=pl.col("street").replace_strict(STREETS, return_dtype=pl.Int8))
    # the street on which each player folded (99 = never folded)
    fs = (act.filter(pl.col("action") == "fold").group_by("hand_id", "pid").agg(fold_street=pl.col("street_n").min())
          .with_columns(pl.col("fold_street").cast(pl.Int8)))
    live = (st.join(fs, on=["hand_id", "pid"], how="left")
            .with_columns(fold_street=pl.col("fold_street").fill_null(99))
            .filter(pl.col("fold_street") >= pl.col("street_n"))
            .with_columns(rank_live=(pl.col("hr").rank(method="min").over(["hand_id", "street_n"]) - 1).cast(pl.Int8),
                          n_live=pl.len().over(["hand_id", "street_n"]).cast(pl.Int8))
            .with_columns(is_best_live=(pl.col("rank_live") == 0).cast(pl.Int8),
                          beat_frac=((pl.col("n_live") - 1 - pl.col("rank_live")) / pl.max_horizontal(pl.col("n_live") - 1, 1)).cast(pl.Float32))
            .select("hand_id", "pid", "street_n", "rank_live", "n_live", "is_best_live", "beat_frac"))
    act = act.join(st, on=["hand_id", "pid", "street_n"], how="left").join(live, on=["hand_id", "pid", "street_n"], how="left")
    bb = pl.col("big_blind")
    aggr = pl.col("action").is_in(["bet", "raise"]) | ((pl.col("action") == "all_in") & (pl.col("amount") > pl.col("to_call")))
    act = act.sort("hand_id", "action_no").with_columns(
        y=pl.col("action").replace_strict(ACTS, return_dtype=pl.Int8),
        aggr=aggr.cast(pl.Int8),
        pot_bb=(pl.col("pot_before") / bb).cast(pl.Float32),
        to_call_bb=(pl.col("to_call") / bb).cast(pl.Float32),
        stack_bb=(pl.col("stack_before") / bb).cast(pl.Float32),
        pot_odds=(pl.col("to_call") / pl.max_horizontal(pl.col("pot_before") + pl.col("to_call"), 1)).cast(pl.Float32),
        rel_pos=((pl.col("seat_no") - pl.col("button_seat")) % 6).cast(pl.Int8),
        facing=(pl.col("to_call") > 0).cast(pl.Int8),
        hr_pct=pl.when(pl.col("hr").is_null()).then(-1.0).otherwise(pl.col("hr") / 7462).cast(pl.Float32),
        rank_pos=pl.col("rank_pos").fill_null(-1).cast(pl.Int8),
        is_best=pl.col("is_best").fill_null(-1).cast(pl.Int8),
        rank_live=pl.col("rank_live").fill_null(-1).cast(pl.Int8),
        n_live=pl.col("n_live").fill_null(-1).cast(pl.Int8),
        is_best_live=pl.col("is_best_live").fill_null(-1).cast(pl.Int8),
        beat_frac=pl.col("beat_frac").fill_null(-1.0).cast(pl.Float32),
    ).with_columns(
        is_blind=((pl.col("street") == "preflop") & (pl.col("rel_pos").is_in([1, 2]))).cast(pl.Int8),
        n_raises_before=(pl.col("aggr").cum_sum().over("hand_id") - pl.col("aggr")).cast(pl.Int8),
        my_raises_before=(pl.col("aggr").cum_sum().over(["hand_id", "pid"]) - pl.col("aggr")).cast(pl.Int8),
        street_actions_before=pl.int_range(pl.len()).over(["hand_id", "street"]).cast(pl.Int8),
        n_active_start=pl.col("players_active").first().over("hand_id").cast(pl.Int8),
    )
    print("action table", act.height, f"{time.time()-t:.0f}s", flush=True)
    act = act.with_columns(amount_bb=(pl.col("amount") / bb).cast(pl.Float32))
    return act.select(["hand_id", "action_no", "pid", "phase", "y", "aggr", "amount_bb"] + FEATS)


def policy():
    import lightgbm as lgb
    from sklearn.metrics import log_loss
    t = time.time()
    act = action_table()
    # exclude hands of the labelled positive pairs from the baseline fit
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    pos = lab[lab.label == 1]
    pids = set(pos.player_1.map(pm)) | set(pos.player_2.map(pm))
    bad = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(
        pl.col("pid_a").is_in(list(pids)) & pl.col("pid_b").is_in(list(pids))).select("hand_id").unique().collect()
    print("hands excluded from the baseline fit:", bad.height, f"{time.time()-t:.0f}s", flush=True)
    train = act.join(bad.with_columns(bad=pl.lit(1, pl.Int8)), on="hand_id", how="left").filter(pl.col("bad").is_null()).drop("bad")
    rng = np.random.RandomState(SEED)
    idx = rng.choice(train.height, size=min(4_000_000, train.height), replace=False)
    tr = train[idx]
    X = tr.select(FEATS).to_numpy().astype(np.float32); y = tr["y"].to_numpy().astype(int)
    hold = rng.choice(len(y), size=200_000, replace=False); mask = np.ones(len(y), bool); mask[hold] = False
    par = dict(objective="multiclass", num_class=5, n_estimators=400, learning_rate=0.06, num_leaves=63,
               min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
               n_jobs=N_JOBS, verbose=-1, random_state=SEED)
    Xa = act.select(FEATS).to_numpy().astype(np.float32)
    st_tr = tr["street_n"].to_numpy(); st_all = act["street_n"].to_numpy()
    P = np.zeros((len(Xa), 5), np.float32)
    streets = [0, 3, 4, 5] if PER_STREET else [None]
    for sv in streets:
        trm = mask if sv is None else (mask & (st_tr == sv))
        allm = np.ones(len(Xa), bool) if sv is None else (st_all == sv)
        m = lgb.LGBMClassifier(**par).fit(X[trm], y[trm])
        hm = hold if sv is None else hold[st_tr[hold] == sv]
        if len(hm):
            ph_ = m.predict_proba(X[hm])
            print(f"policy model street={sv}: n={trm.sum()} holdout logloss={log_loss(y[hm], ph_, labels=list(range(5))):.4f} "
                  f"acc={(ph_.argmax(1) == y[hm]).mean():.4f}", flush=True)
        P[allm] = m.predict_proba(Xa[allm]).astype(np.float32)
    ya = act["y"].to_numpy().astype(int)
    p_obs = np.clip(P[np.arange(len(ya)), ya], 1e-6, 1)
    surprise = -np.log(p_obs)
    # directional deviations: passive when the model expects aggression, and vice versa
    p_fold, p_call, p_aggr = P[:, 0], P[:, 2], P[:, 3] + P[:, 4]
    out = act.select("hand_id", "action_no", "pid", "phase").with_columns(
        surprise=pl.Series(surprise.astype(np.float32)),
        p_obs=pl.Series(p_obs.astype(np.float32)),
        surp_fold=pl.Series((-np.log(np.clip(p_fold, 1e-6, 1)) * (ya == 0)).astype(np.float32)),
        surp_call=pl.Series((-np.log(np.clip(p_call, 1e-6, 1)) * (ya == 2)).astype(np.float32)),
        surp_aggr=pl.Series((-np.log(np.clip(p_aggr, 1e-6, 1)) * (ya >= 3)).astype(np.float32)),
        exp_aggr=pl.Series(p_aggr), exp_fold=pl.Series(p_fold),
        dev_passive=pl.Series((p_aggr * ((ya == 0) | (ya == 1) | (ya == 2))).astype(np.float32)),
        dev_aggr=pl.Series((p_fold * (ya >= 3)).astype(np.float32)),
        dev_fold=pl.Series((((ya == 0) * (1 - p_fold))).astype(np.float32)),
    )
    # --- bet-size model: how large is this bet/raise compared with what the situation calls for?
    is_bet = ya == 3
    tgt = np.log1p(act["amount_bb"].to_numpy() / np.maximum(act["pot_bb"].to_numpy(), 0.5))
    Xb = Xa[is_bet]; yb = tgt[is_bet]
    keep = np.zeros(len(ya), bool); keep[np.where(is_bet)[0]] = True
    trb = keep & ~np.isin(np.arange(len(ya)), np.where(act["bad_hand"].to_numpy())[0]) if "bad_hand" in act.columns else keep
    hb = rng.choice(np.where(is_bet)[0], size=min(1_500_000, int(is_bet.sum())), replace=False)
    ho = hb[:100_000]; fit_idx = hb[100_000:]
    ms = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=200,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=N_JOBS, verbose=-1,
                           random_state=SEED).fit(Xa[fit_idx], tgt[fit_idx])
    pred_ho = ms.predict(Xa[ho])
    sd = float(np.std(tgt[ho] - pred_ho))
    print(f"bet-size model: holdout RMSE={np.sqrt(np.mean((tgt[ho]-pred_ho)**2)):.4f} "
          f"(std of target {np.std(tgt[ho]):.4f}) -> R2={1-np.var(tgt[ho]-pred_ho)/np.var(tgt[ho]):.3f}", flush=True)
    resid = np.zeros(len(ya), np.float32)
    resid[is_bet] = ((tgt[is_bet] - ms.predict(Xa[is_bet])) / max(sd, 1e-6)).astype(np.float32)
    out = out.with_columns(size_resid=pl.Series(resid), size_absresid=pl.Series(np.abs(resid)))
    out.write_parquet(WORK / "action_policy.parquet")
    print("policy done", out.shape, f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    if "--strength" in sys.argv:
        strength()
    if "--policy" in sys.argv:
        policy()
