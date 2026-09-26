"""Token sequences for the positive pairs' hands (evidence vs other), for a sequence model over actions.
Per action: role (0=a, 1=b, 2=other), street, action type, amount/pot bucket, to_call/pot bucket, policy surprise,
expected-aggression, actor's hand-rank pct (street strength), players_active.  -> work/seq_tokens.parquet"""
import time, numpy as np, pandas as pd, polars as pl
from config import DATA, WORK
t = time.time()
pm = pl.read_parquet(WORK / "players_map.parquet")
lab = pd.read_csv(DATA / "development_labels.csv"); pmd = pm.to_pandas().set_index("player_id").pid
pos = lab[lab.label == 1].copy(); pos["pid_a"] = pos.player_1.map(pmd); pos["pid_b"] = pos.player_2.map(pmd)
ev = pd.read_csv(DATA / "development_evidence.csv"); evk = set(zip(ev.pair_id, ev.hand_id))
keys = pl.DataFrame(pos[["pid_a", "pid_b", "pair_id"]]).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
import glob
ph = (pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == "development")
        .select("pid_a", "pid_b", "hand_id").join(keys.lazy(), on=["pid_a", "pid_b"]).collect())
ph = ph.with_columns(y=pl.Series([int((p, h) in evk) for p, h in zip(ph["pair_id"], ph["hand_id"])]).cast(pl.Int8))
print("pair-hands", ph.height, "evidence", int(ph["y"].sum()), f"{time.time()-t:.0f}s", flush=True)
act = (pl.read_parquet(DATA / "actions.parquet").join(pm, on="player_id").drop("player_id")
         .join(ph.select("hand_id").unique(), on="hand_id"))
pol = pl.read_parquet(WORK / "action_policy.parquet").select("hand_id", "action_no", "surprise", "exp_aggr", "exp_fold")
act = act.join(pol, on=["hand_id", "action_no"], how="left")
hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "big_blind"])
act = act.join(hands, on="hand_id")
st = pl.read_parquet(WORK / "street_strength.parquet").select("hand_id", "pid", "street_n", "hr")
act = act.with_columns(street_n=pl.col("street").replace_strict({"preflop": 0, "flop": 3, "turn": 4, "river": 5}, return_dtype=pl.Int8))
act = act.join(st, on=["hand_id", "pid", "street_n"], how="left")
ACTS = {"fold": 0, "check": 1, "call": 2, "bet": 3, "raise": 4, "all_in": 5}
act = act.with_columns(
    act_i=pl.col("action").replace_strict(ACTS, return_dtype=pl.Int8),
    street_i=pl.col("street").replace_strict({"preflop": 0, "flop": 1, "turn": 2, "river": 3}, return_dtype=pl.Int8),
    amt_pot=(pl.col("amount") / pl.max_horizontal(pl.col("pot_before"), 1)).clip(0, 5).cast(pl.Float32),
    call_pot=(pl.col("to_call") / pl.max_horizontal(pl.col("pot_before"), 1)).clip(0, 5).cast(pl.Float32),
    pot_bb=(pl.col("pot_before") / pl.col("big_blind")).clip(0, 400).cast(pl.Float32),
    hr_pct=pl.when(pl.col("hr").is_null()).then(-1.0).otherwise(pl.col("hr") / 7462).cast(pl.Float32),
    surprise=pl.col("surprise").fill_null(0.0).cast(pl.Float32), exp_aggr=pl.col("exp_aggr").fill_null(0.0).cast(pl.Float32),
    exp_fold=pl.col("exp_fold").fill_null(0.0).cast(pl.Float32), players_active=pl.col("players_active").cast(pl.Float32))
# expand to (pair, hand) rows: role relative to the pair
rows = ph.join(act.select("hand_id", "action_no", "pid", "act_i", "street_i", "amt_pot", "call_pot", "pot_bb", "hr_pct", "surprise", "exp_aggr", "exp_fold", "players_active"), on="hand_id")
rows = rows.with_columns(role=pl.when(pl.col("pid") == pl.col("pid_a")).then(0).when(pl.col("pid") == pl.col("pid_b")).then(1).otherwise(2).cast(pl.Int8)).sort("pair_id", "hand_id", "action_no")
seq = rows.group_by("pair_id", "hand_id", maintain_order=True).agg(
    pl.col("y").first(), pl.col("role"), pl.col("act_i"), pl.col("street_i"), pl.col("amt_pot"), pl.col("call_pot"), pl.col("pot_bb"),
    pl.col("hr_pct"), pl.col("surprise"), pl.col("exp_aggr"), pl.col("exp_fold"), pl.col("players_active"), pl.len().alias("n_act"))
seq.write_parquet(WORK / "seq_tokens.parquet")
print("sequences", seq.height, "mean length", round(float(seq["n_act"].mean()), 1), "max", int(seq["n_act"].max()), f"{time.time()-t:.0f}s")
