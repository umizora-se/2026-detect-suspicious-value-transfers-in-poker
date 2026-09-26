"""Session metadata per pair: how much of each player's time at the table is spent together, whether they
arrive / leave together, and how they are seated. None of the behavioural features see this.
Output: work/meta_{phase}.parquet with columns meta_* (no hand subsample: these describe the session)."""
import time
import polars as pl
from config import DATA, WORK, MIN_SHARED

t = time.time()
players = pl.read_parquet(WORK / "players_map.parquet")
hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "table_id", "started_at", "phase"])
seats = (pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "seat_no"]).join(players, on="player_id").drop("player_id")
         .join(hands, on="hand_id"))
# hand index within the table session
# a table's session spans both phases (development first, evaluation after); every index and count must
# be taken WITHIN the phase, otherwise evaluation pairs sit at positions the model never saw in training
tab = hands.sort("table_id", "phase", "started_at").with_columns(hidx=pl.int_range(pl.len()).over(["table_id", "phase"]), tlen=pl.len().over(["table_id", "phase"]))
seats = seats.join(tab.select("hand_id", "hidx", "tlen"), on="hand_id")
# per player-table: hands played, first / last hand index
pt = seats.group_by("table_id", "phase", "pid").agg(n=pl.len(), first=pl.col("hidx").min(), last=pl.col("hidx").max())
# pairs: self-join seats on hand
a = seats.select("hand_id", "table_id", "phase", "hidx", "tlen", pid_a=pl.col("pid"), seat_a=pl.col("seat_no"))
b = seats.select("hand_id", pid_b=pl.col("pid"), seat_b=pl.col("seat_no"))
ph = a.join(b, on="hand_id").filter(pl.col("pid_a") < pl.col("pid_b"))
ph = ph.with_columns(sd=((pl.col("seat_b") - pl.col("seat_a")) % 6))
g = ph.group_by("pid_a", "pid_b", "table_id", "phase").agg(
    shared=pl.len(), s_first=pl.col("hidx").min(), s_last=pl.col("hidx").max(), tlen=pl.col("tlen").first(),
    meta_adj_r=pl.col("sd").is_in([1, 5]).mean(), meta_opp_r=(pl.col("sd") == 3).mean(),
    meta_seat_mode_r=(pl.col("sd").value_counts(sort=True).struct.field("count").first() / pl.len()),
    meta_seat_n=pl.col("sd").n_unique(),
).filter(pl.col("shared") >= MIN_SHARED)
g = (g.join(pt.rename({"pid": "pid_a", "n": "n_a", "first": "first_a", "last": "last_a"}), on=["table_id", "phase", "pid_a"])
      .join(pt.rename({"pid": "pid_b", "n": "n_b", "first": "first_b", "last": "last_b"}), on=["table_id", "phase", "pid_b"]))
g = g.with_columns(
    meta_co_min=pl.col("shared") / pl.min_horizontal("n_a", "n_b"), meta_co_max=pl.col("shared") / pl.max_horizontal("n_a", "n_b"),
    meta_co_a=pl.col("shared") / pl.col("n_a"), meta_co_b=pl.col("shared") / pl.col("n_b"),
    meta_n_min=pl.min_horizontal("n_a", "n_b") / pl.col("tlen"), meta_n_max=pl.max_horizontal("n_a", "n_b") / pl.col("tlen"),
    meta_arrive_gap=(pl.col("first_a") - pl.col("first_b")).abs() / pl.col("tlen"),
    meta_leave_gap=(pl.col("last_a") - pl.col("last_b")).abs() / pl.col("tlen"),
    meta_span_r=(pl.col("s_last") - pl.col("s_first") + 1) / pl.col("tlen"),
    meta_dense=pl.col("shared") / (pl.col("s_last") - pl.col("s_first") + 1),
    meta_first_r=pl.col("s_first") / pl.col("tlen"), meta_last_r=pl.col("s_last") / pl.col("tlen"),
).with_columns(meta_together=pl.col("meta_co_min") * (1 - pl.col("meta_arrive_gap")) * (1 - pl.col("meta_leave_gap")))
for phase in ("development", "evaluation"):
    out = g.filter(pl.col("phase") == phase).select(["pid_a", "pid_b"] + [c for c in g.columns if c.startswith("meta_")]).sort("pid_a", "pid_b")
    out.write_parquet(WORK / f"meta_{phase}.parquet"); print(phase, out.shape, f"{time.time()-t:.0f}s", flush=True)
