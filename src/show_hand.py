"""Print a hand as an action log with hole cards, for case review.
usage: python3 show_hand.py HAND_ID [HAND_ID ...]   (or import show(hand_id, highlight={pid,...}))"""
import sys
import polars as pl
from config import DATA, WORK

_h = pl.read_parquet(DATA / "hands.parquet"); _s = pl.read_parquet(DATA / "seats.parquet"); _a = pl.read_parquet(DATA / "actions.parquet")
_pm = pl.read_parquet(WORK / "players_map.parquet")
_s = _s.join(_pm, on="player_id"); _a = _a.join(_pm, on="player_id")


def show(hand_id, highlight=()):
    h = _h.filter(pl.col("hand_id") == hand_id).row(0, named=True)
    seats = _s.filter(pl.col("hand_id") == hand_id).sort("seat_no")
    bb = h["big_blind"]
    print(f"=== {hand_id}  table {h['table_id']}  phase {h['phase']}  bb {bb}  button seat {h['button_seat']}  board [{h.get('board_cards') or ''}]")
    for r in seats.iter_rows(named=True):
        tag = "*" if r["pid"] in highlight else " "
        print(f"  {tag} seat {r['seat_no']} pid {r['pid']:5d}  {r['hole_card_1']} {r['hole_card_2']}  stack {r['starting_stack']/bb:6.1f}bb  net {r['net_chips']/bb:+7.1f}bb"
              f"  {'SD' if r['went_to_showdown'] else '  '} {'won' if r['won_share'] > 0 else '   '}")
    acts = _a.filter(pl.col("hand_id") == hand_id).sort("action_no")
    street = None
    for r in acts.iter_rows(named=True):
        if r["street"] != street:
            street = r["street"]; print(f"  -- {street}")
        tag = "*" if r["pid"] in highlight else " "
        amt = f"{r['amount']/bb:.1f}bb" if r["amount"] else ""
        print(f"    {tag} pid {r['pid']:5d} {r['action']:7s} {amt:>8s}   pot {r['pot_before']/bb:6.1f}  to_call {r['to_call']/bb:5.1f}  active {r['players_active']}")


if __name__ == "__main__":
    for hid in sys.argv[1:]:
        show(hid)
