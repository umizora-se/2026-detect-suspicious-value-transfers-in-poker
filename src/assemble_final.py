"""Reproduce the v45 recipe on a fresh base build: rank-average risk with v30 (except other_coordination-flagged pairs, which keep
the global-only rank), then assign a family to every pair in the top-1500 by risk_score.
usage: python3 assemble_final.py <base.csv> <out.csv>"""
import sys, numpy as np, pandas as pd
from config import WORK, FAMILIES
base = pd.read_csv(sys.argv[1]); v30 = pd.read_csv(WORK / "submission_v30.csv").set_index("pair_id").loc[base.pair_id].reset_index()
flag = (base.predicted_behavior == "other_coordination").values
r = 0.5 * base.risk_score.rank(pct=True) + 0.5 * v30.risk_score.rank(pct=True)
out = base.copy(); out["risk_score"] = np.where(flag, base.risk_score.values, r.clip(0, 1).values)
es = pd.read_parquet(WORK / "eval_scores.parquet")[["pair_id"] + ["p_" + f for f in FAMILIES]].set_index("pair_id").loc[out.pair_id]
fam = np.array(FAMILIES)[es.values.argmax(1)]; rk = out.risk_score.rank(ascending=False)
ext = (out.predicted_behavior == "none").values & (rk <= 1500).values
out.loc[ext, "predicted_behavior"] = fam[ext]
out.to_csv(sys.argv[2], index=False)
print("assembled", sys.argv[2], "| flagged other:", int(flag.sum()), "| family extended:", int(ext.sum()), "|", out.predicted_behavior.value_counts().to_dict())
