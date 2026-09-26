import numpy as np, pandas as pd
from config import WORK, DATA, SEED
from ranker_ablate import load
from evidence import CONS_PROPS, DIR_FEATS, map5_from_scores, consensus
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load()
print("dir columns present:", [c for c in DIR_FEATS if c in ph.columns], " std:", {c: round(float(ph[c].std()), 3) for c in DIR_FEATS if c in ph.columns})
S.ph = ph
eo = pd.read_parquet(WORK / "evidence_dev_oof.parquet")[["pair_id", "hand_id", "oof_rank"]]
s1p = ph[["pair_id", "hand_id"]].merge(eo, on=["pair_id", "hand_id"], how="left").oof_rank.values
print("pipeline stage-1 OOF MAP@5:", round(map5_from_scores(ph, s1p, rel), 4))
S.consensus = consensus   # evidence.consensus with the 22 props
for name in ("pipeline s1", "experiment s1"):
    s1 = s1p if name == "pipeline s1" else np.load(WORK / "stage1_oof_seeds.npy")[1]
    r, two = stage2(s1, K=12, trunc=10); print(f"{name:14s} + CONS22 stage2 (seed42): {r['all']}", flush=True)
