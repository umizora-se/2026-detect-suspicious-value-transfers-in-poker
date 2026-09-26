"""Compact summary of the evidence hands of the highest-risk evaluation pairs in a submission, for case-review selection."""
import sys, numpy as np, pandas as pd, polars as pl
from config import DATA, WORK
sub = pd.read_csv(WORK / sys.argv[1]); ep = pd.read_csv(DATA / "evaluation_pairs.csv")
pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
ep["pid_a"] = ep.player_1.map(pm); ep["pid_b"] = ep.player_2.map(pm)
d = sub.merge(ep[["pair_id", "player_1", "player_2", "pid_a", "pid_b"]], on="pair_id").sort_values("risk_score", ascending=False)
hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "big_blind", "board_cards"]).to_pandas().set_index("hand_id")
seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "hole_card_1", "hole_card_2", "net_chips", "went_to_showdown", "folded"]).to_pandas()
acts = pl.read_parquet(DATA / "actions.parquet", columns=["hand_id", "action_no", "street", "player_id", "action", "amount", "to_call"]).to_pandas()
S = {k: g for k, g in seats.groupby("hand_id")}; A = {k: g.sort_values("action_no") for k, g in acts.groupby("hand_id")}
lo, hi = int(sys.argv[2]), int(sys.argv[3])
for _, r in d.iloc[lo:hi].iterrows():
    print(f"\n##### {r.pair_id}  risk {r.risk_score:.4f}  family {r.predicted_behavior}   players {r.player_1} / {r.player_2}")
    for i in (1, 2, 3):
        h = r[f"evidence_hand_{i}"]
        if h == "NO_EVIDENCE": continue
        bb = float(hands.at[h, "big_blind"]); board = hands.at[h, "board_cards"] or "-"
        st = S[h].set_index("player_id")
        ca = st.loc[r.player_1]; cb = st.loc[r.player_2]
        aa = A[h][A[h].player_id.isin([r.player_1, r.player_2])]
        seq = " ".join(f"{'A' if x.player_id == r.player_1 else 'B'}:{x.street[:2]}-{x.action}{('%.0f' % (x.amount / bb)) if x.amount and x.amount > 0 else ''}" for x in aa.itertuples())
        print(f"  {h}  board [{board}]  A {ca.hole_card_1}{ca.hole_card_2} net {ca.net_chips/bb:+.1f}bb {'SD' if ca.went_to_showdown else ''} | B {cb.hole_card_1}{cb.hole_card_2} net {cb.net_chips/bb:+.1f}bb {'SD' if cb.went_to_showdown else ''}")
        print(f"     {seq}")
