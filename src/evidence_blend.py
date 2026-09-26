"""Does blending the hand-PU score into the evidence ranking improve MAP@5? (dev positives, OOF everywhere)"""
import numpy as np, pandas as pd, polars as pl
from config import DATA, WORK, FAMILIES
from evidence import map5_from_scores
d = pd.read_parquet(WORK / "evidence_dev_oof.parquet")          # pair_id, hand_id, behavior_family, y, oof (binary), oof_f
ev = pd.read_csv(DATA / "development_evidence.csv"); rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
hp = pl.read_parquet(WORK / "handpu_train_oof.parquet").to_pandas()
d = d.merge(hp.drop(columns=["pid_a", "pid_b"]), on=["pair_id", "hand_id"], how="left")
d["ord"] = np.arange(len(d)); d["started_at"] = d["ord"]
g = d.pair_id.values
rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
base = d.oof_f.values  # binary family-specific OOF (lambdarank OOF not stored; use as proxy)
print(f"family binary ranker MAP@5={map5_from_scores(d, base, rel):.4f}")
print(f"hand-PU score alone MAP@5={map5_from_scores(d, d.s_pu.values, rel):.4f}")
for w in [0.1, 0.2, 0.3, 0.5]:
    s = (1 - w) * rn(base) + w * rn(d.s_pu.values)
    print(f"blend w_pu={w}: MAP@5={map5_from_scores(d, s, rel):.4f}")
if "s_pu_dire" in d:
    fam_col = d.behavior_family.map({"directed_transfer": "s_pu_dire", "soft_play": "s_pu_soft", "coordinated_isolation": "s_pu_coor"})
    spf = np.array([d.at[i, c] for i, c in zip(d.index, fam_col)])
    for w in [0.2, 0.3, 0.5]:
        s = (1 - w) * rn(base) + w * rn(spf)
        print(f"blend family hand-PU w={w}: MAP@5={map5_from_scores(d, s, rel):.4f}")
