"""v42 = rank-avg(v42_base, v30) for ordinary pairs; pairs flagged other_coordination keep v42_base's global-only rank and label."""
import pandas as pd, numpy as np
from config import WORK
base = pd.read_csv(WORK / "submission_v42_base.csv"); v30 = pd.read_csv(WORK / "submission_v30.csv").set_index("pair_id").loc[base.pair_id].reset_index()
flag = (base.predicted_behavior == "other_coordination").values
r = 0.5 * base.risk_score.rank(pct=True) + 0.5 * v30.risk_score.rank(pct=True)
out = base.copy(); out["risk_score"] = np.where(flag, base.risk_score.values, r.clip(0, 1).values)
out.to_csv(WORK / "submission_v42.csv", index=False)
es = pd.read_parquet(WORK / "eval_scores.parquet")
print("flagged other_coordination:", int(flag.sum()), " of which in top-1000 by v41 risk:", int(flag[base.pair_id.isin(pd.read_csv(WORK / 'submission_v41.csv').sort_values('risk_score', ascending=False).pair_id.head(1000))].sum()))
print("ovr_ratio quantiles among risk_prob>=0.3:", np.quantile(es.ovr_ratio[es.risk_prob >= 0.3], [0.05, 0.25, 0.5, 0.75]).round(3), " n(risk_prob>=0.3):", int((es.risk_prob >= 0.3).sum()))
print("families:", out.predicted_behavior.value_counts().to_dict())
