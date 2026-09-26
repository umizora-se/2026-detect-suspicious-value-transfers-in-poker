"""For a (pair_id, hand_id): board, both members' hole cards, exact hand category at showdown, winner, and the full action log."""
import sys, pandas as pd, polars as pl
from treys import Card, Evaluator
from config import DATA, WORK
ev_ = Evaluator()
ep = pd.read_csv(DATA / "evaluation_pairs.csv").set_index("pair_id")
hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "big_blind", "board_cards"]).to_pandas().set_index("hand_id")
seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "hole_card_1", "hole_card_2", "net_chips", "won_share", "went_to_showdown"]).to_pandas()
acts = pl.read_parquet(DATA / "actions.parquet", columns=["hand_id", "action_no", "street", "player_id", "action", "amount", "pot_before", "to_call"]).to_pandas()
def cat(board, h1, h2):
    if not board: return "(preflop only)"
    b = [Card.new(c) for c in board.split()]
    if len(b) < 3: return "(no board)"
    s = ev_.evaluate(b, [Card.new(h1), Card.new(h2)]); return f"{ev_.class_to_string(ev_.get_rank_class(s))} (rank {s})"
for pair_id, hand_id in zip(sys.argv[1::2], sys.argv[2::2]):
    p1, p2 = ep.loc[pair_id, "player_1"], ep.loc[pair_id, "player_2"]
    bb = float(hands.at[hand_id, "big_blind"]); board = hands.at[hand_id, "board_cards"] or ""
    st = seats[seats.hand_id == hand_id].set_index("player_id")
    print(f"\n=== {pair_id} / {hand_id}   board [{board or '-'}]  bb={bb:g}")
    for tag, p in (("A", p1), ("B", p2)):
        r = st.loc[p]; print(f"  {tag} {p}  {r.hole_card_1} {r.hole_card_2}  net {r.net_chips/bb:+.1f}bb  won {r.won_share:.2f}  {'showdown' if r.went_to_showdown else ''}  -> {cat(board, r.hole_card_1, r.hole_card_2)}")
    others = [(p, r) for p, r in st.iterrows() if p not in (p1, p2) and (r.net_chips != 0 or r.went_to_showdown)]
    for p, r in others: print(f"  (other {p[:8]} {r.hole_card_1} {r.hole_card_2} net {r.net_chips/bb:+.1f}bb {'SD' if r.went_to_showdown else ''} -> {cat(board, r.hole_card_1, r.hole_card_2)})")
    a = acts[acts.hand_id == hand_id].sort_values("action_no")
    for x in a.itertuples():
        who = "A" if x.player_id == p1 else ("B" if x.player_id == p2 else "  ")
        amt = f" {x.amount/bb:.1f}bb" if x.amount and x.amount > 0 else ""
        print(f"    {who} {x.street:8s} {x.action:7s}{amt:>9s}   pot {x.pot_before/bb:6.1f}  to_call {x.to_call/bb:5.1f}")
