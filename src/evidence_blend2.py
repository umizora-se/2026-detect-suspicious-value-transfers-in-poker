"""Blend LambdaRank (LightGBM) and GRU evidence scores on dev OOF -> MAP@5 by weight."""
import numpy as np, pandas as pd
from config import DATA, WORK, FAMILIES
from evidence import map5_from_scores
d = pd.read_parquet(WORK / "evidence_dev_oof.parquet").merge(pd.read_parquet(WORK / "seq_evidence_dev_oof.parquet")[["pair_id", "hand_id", "s_gru"]], on=["pair_id", "hand_id"])
ev = pd.read_csv(DATA / "development_evidence.csv"); rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
d["started_at"] = np.arange(len(d)); g = d.pair_id.values
rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
print(f"lambdarank MAP@5={map5_from_scores(d, d.oof_rank.values, rel):.4f}   gru MAP@5={map5_from_scores(d, d.s_gru.values, rel):.4f}")
for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    s = (1 - w) * rn(d.oof_rank.values) + w * rn(d.s_gru.values)
    line = f"w_gru={w}: MAP@5={map5_from_scores(d, s, rel):.4f}"
    for f in FAMILIES:
        mk = (d.behavior_family == f).values
        line += f"  {f[:4]}={map5_from_scores(d[mk], s[mk], rel):.3f}"
    print(line)
