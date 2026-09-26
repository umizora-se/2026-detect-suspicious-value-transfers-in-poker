"""Decision-equity features: for every action of the two pair members, the actor's TRUE equity given all live players' hole
cards (Monte Carlo over the remaining board; exact on the river), the EV of the chosen action, and how much of the chips
committed flow to the partner in expectation. Per (pair, hand) aggregates -> work/eq_{tag}.parquet
usage: python3 equity_feats.py dev   (positive development pairs)"""
import sys, time, numpy as np, pandas as pd, polars as pl
from multiprocessing import Pool
from config import DATA, WORK, SEED
NS = 120   # Monte Carlo samples per decision (flop / preflop); turn is enumerated exactly
_ev = None; _deck = None

def _init():
    global _ev, _deck
    from treys import Evaluator, Card
    _ev = Evaluator(); _deck = {s: Card.new(s) for s in (r + u for r in "23456789TJQKA" for u in "shdc")}

def _equities(board, live, dead, rng):
    """live: {pid: (c1, c2)} treys ints. returns {pid: win share}"""
    from itertools import combinations
    used = set(board) | {c for h in dead for c in h}
    rest = [c for c in _deck.values() if c not in used]; need = 5 - len(board)
    if need == 0: runs = [()]
    elif need == 1: runs = [(c,) for c in rest]
    else: runs = [tuple(rng.choice(rest, need, replace=False)) for _ in range(NS)]
    share = {p: 0.0 for p in live}
    for r in runs:
        b = list(board) + [int(x) for x in r]; sc = {p: _ev.evaluate(b, list(h)) for p, h in live.items()}; best = min(sc.values())
        w = [p for p, v in sc.items() if v == best]
        for p in w: share[p] += 1.0 / len(w)
    return {p: v / len(runs) for p, v in share.items()}

def _hand(args):
    hid, bb, board_s, seats, acts, pairs = args          # seats: [(pid, c1, c2)], acts: [(no, street, pid, action, amount, pot_before, to_call)], pairs: [(pa, pb)]
    rng = np.random.RandomState(abs(hash(hid)) % (2 ** 31))
    hole = {p: (_deck[a], _deck[b]) for p, a, b in seats}; board_all = [_deck[c] for c in board_s.split()] if board_s else []
    nb = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}; folded = set(); members = {p for pr in pairs for p in pr}; rows = []; cache = {}
    for no, street, pid, action, amount, pot, to_call in acts:
        if pid in members and pid not in folded:
            live = {p: h for p, h in hole.items() if p not in folded}
            key = (street, tuple(sorted(live)))
            if key not in cache: cache[key] = _equities(board_all[:nb[street]], live, hole.values(), rng) if len(live) > 1 else {pid: 1.0}
            eq = cache[key]; e = eq.get(pid, 0.0); a = (amount or 0) / bb; P = pot / bb; tc = to_call / bb
            ev_put = e * (P + a) - a if a > 0 else 0.0                       # EV of the chips committed (no future betting)
            fold_loss = max(0.0, e * (P + tc) - tc) if action == "fold" else 0.0   # +EV call that was folded
            rows.append((pid, e, a, max(0.0, -ev_put), fold_loss, {q: eq.get(q, 0.0) for q in members if q != pid and q not in folded}))
        if action == "fold": folded.add(pid)
    out = []
    for pa, pb in pairs:
        f = {"hand_id": hid, "pid_a": pa, "pid_b": pb}
        for me, other, tag in ((pa, pb, "a"), (pb, pa, "b")):
            r = [x for x in rows if x[0] == me]
            f[f"eq_loss_{tag}"] = sum(x[3] for x in r); f[f"eq_foldloss_{tag}"] = sum(x[4] for x in r)
            f[f"eq_dump_{tag}"] = sum(x[2] * x[5].get(other, 0.0) for x in r)       # chips committed x partner's equity
            f[f"eq_minput_{tag}"] = min([x[1] for x in r if x[2] > 0], default=1.0)  # lowest equity at which chips went in
            f[f"eq_maxfold_{tag}"] = max([x[1] for x in r if x[4] > 0], default=0.0)
        out.append(f)
    return out

def build(tag, pair_hands):
    """pair_hands: DataFrame pid_a, pid_b, hand_id"""
    t = time.time(); pm = pl.read_parquet(WORK / "players_map.parquet")
    hids = pl.DataFrame({"hand_id": pair_hands.hand_id.unique()})
    hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "big_blind", "board_cards"]).join(hids, on="hand_id").with_columns(pl.col("board_cards").fill_null(""))
    seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "hole_card_1", "hole_card_2"]).join(hids, on="hand_id").join(pm, on="player_id")
    acts = pl.read_parquet(DATA / "actions.parquet", columns=["hand_id", "action_no", "street", "player_id", "action", "amount", "pot_before", "to_call"]).join(hids, on="hand_id").join(pm, on="player_id").sort("hand_id", "action_no")
    S = {h: list(zip(g["pid"], g["hole_card_1"], g["hole_card_2"])) for h, g in seats.to_pandas().groupby("hand_id")}
    A = {h: list(zip(g["action_no"], g["street"], g["pid"], g["action"], g["amount"].fillna(0), g["pot_before"], g["to_call"])) for h, g in acts.to_pandas().groupby("hand_id")}
    PR = {h: list(zip(g["pid_a"].astype(int), g["pid_b"].astype(int))) for h, g in pair_hands.groupby("hand_id")}
    H = hands.to_pandas().set_index("hand_id")
    jobs = [(h, float(H.at[h, "big_blind"]), H.at[h, "board_cards"], S[h], A.get(h, []), PR[h]) for h in PR]
    print(tag, "hands", len(jobs), f"prep {time.time()-t:.0f}s", flush=True)
    with Pool(8, initializer=_init) as p: res = p.map(_hand, jobs, chunksize=200)
    out = pd.DataFrame([r for rr in res for r in rr])
    for c in ("loss", "foldloss", "dump"):
        out[f"eq_{c}_sum"] = out[f"eq_{c}_a"] + out[f"eq_{c}_b"]; out[f"eq_{c}_max"] = out[[f"eq_{c}_a", f"eq_{c}_b"]].max(axis=1)
    out["eq_minput_min"] = out[["eq_minput_a", "eq_minput_b"]].min(axis=1); out["eq_maxfold_max"] = out[["eq_maxfold_a", "eq_maxfold_b"]].max(axis=1)
    out.to_parquet(WORK / f"eq_{tag}.parquet"); print(tag, "done", out.shape, f"{time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    from ranker_ablate import load
    ph, rel, F, RELF = load(); build("dev", ph[["pid_a", "pid_b", "hand_id"]])
