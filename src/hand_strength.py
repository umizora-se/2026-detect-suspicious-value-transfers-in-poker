"""Hand strength of every seat at the final board (treys 5/6/7-card evaluator).

Output work/seat_strength.parquet: hand_id, pid, hr (1 = best possible .. 7462),
is_best (had the best hand among the six seats), rank_pos (0 = best .. 5).
Hands with no flop get null strength (preflop-only hands carry no board info).
"""
import time
from multiprocessing import Pool
import numpy as np
import polars as pl
from treys import Card, Evaluator
from config import DATA, WORK

_ev = None


def _init():
    global _ev
    _ev = Evaluator()


def _eval_chunk(rows):
    out = np.empty(len(rows), dtype=np.int16)
    cache = {}
    for i, (board, c1, c2) in enumerate(rows):
        b = cache.get(board)
        if b is None:
            b = [Card.new(c) for c in board.split()]
            cache[board] = b
        out[i] = _ev.evaluate(b, [Card.new(c1), Card.new(c2)])
    return out


def main(n_proc=8):
    t = time.time()
    hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "board_cards"])
    hands = hands.with_columns(board_n=pl.col("board_cards").fill_null("").str.split(" ").list.len()
                               .cast(pl.Int8)).with_columns(board_n=pl.when(pl.col("board_cards").fill_null("") == "").then(0).otherwise(pl.col("board_n")))
    seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "hole_card_1", "hole_card_2"])
    players = pl.read_parquet(WORK / "players_map.parquet")
    seats = seats.join(players, on="player_id").drop("player_id").join(hands, on="hand_id")
    todo = seats.filter(pl.col("board_n") >= 3)
    rows = list(zip(todo["board_cards"].to_list(), todo["hole_card_1"].to_list(), todo["hole_card_2"].to_list()))
    print("evaluating", len(rows), "seats", f"{time.time()-t:.0f}s", flush=True)
    chunks = [rows[i::n_proc * 4] for i in range(n_proc * 4)]
    with Pool(n_proc, initializer=_init) as p:
        res = p.map(_eval_chunk, chunks)
    hr = np.empty(len(rows), dtype=np.int16)
    for i, r in enumerate(res):
        hr[i::n_proc * 4] = r
    todo = todo.with_columns(hr=pl.Series(hr)).with_columns(
        rank_pos=pl.col("hr").rank(method="min").over("hand_id").cast(pl.Int8) - 1,
    ).with_columns(is_best=(pl.col("rank_pos") == 0).cast(pl.Int8))
    out = seats.select("hand_id", "pid", "board_n").join(todo.select("hand_id", "pid", "hr", "rank_pos", "is_best"), on=["hand_id", "pid"], how="left")
    out.write_parquet(WORK / "seat_strength.parquet")
    print(out.shape, out.select(pl.col("hr").is_null().mean()).item(), f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
