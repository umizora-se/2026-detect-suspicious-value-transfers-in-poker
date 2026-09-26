"""Rank-average the risk_score of several submission files; behaviour and evidence come from the first.
usage: python3 ensemble_sub.py out.csv base.csv member2.csv [member3.csv ...]"""
import sys, pandas as pd
out, base, members = sys.argv[1], sys.argv[2], sys.argv[3:]
b = pd.read_csv(base); r = b.risk_score.rank(pct=True)
for m in members:
    d = pd.read_csv(m).set_index("pair_id").loc[b.pair_id].reset_index()
    assert (d.pair_id.values == b.pair_id.values).all()
    r = r + d.risk_score.rank(pct=True)
b["risk_score"] = (r / (1 + len(members))).clip(0, 1)
b.to_csv(out, index=False); print("wrote", out, "members", 1 + len(members))
