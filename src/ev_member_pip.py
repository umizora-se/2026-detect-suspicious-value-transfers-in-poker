"""Another stage-1 member: the same family rankers but with the hidden-card hand-PU scores (bak_pip) as the score features."""
import numpy as np, pandas as pd
from config import WORK, SEED
from ranker_ablate import load, cv, BASE
from evidence import map5_from_scores, consensus, FEATS
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
S3 = (SEED, 7, 2024); ET = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
pip = pd.read_parquet(WORK / "bak_pip" / "handpu_train_oof.parquet")[["pair_id", "hand_id", "s_pu", "s_pu_coor", "s_pu_dire", "s_pu_soft"]]
d = ph[["pair_id", "hand_id"]].merge(pip, on=["pair_id", "hand_id"], how="left", suffixes=("", "_pip"))
print("pip scores missing:", int(d.s_pu.isna().sum()), flush=True)
ph2 = ph.copy()
for c in ["s_pu", "s_pu_coor", "s_pu_dire", "s_pu_soft"]:
    ph2[c] = d[c].fillna(0.0).values
r, et_pip = cv(ph2, rel, F, params=ET, seeds=S3); print("ET stage-1 with PIP hand-PU scores:", r, flush=True)
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy"); _, two = stage2(s1, K=12, trunc=10)
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values; ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
print("current blend:", ev(0.5 * rn(two) + 0.5 * rn(et)), " corr(et, et_pip) within pairs:", round(float(pd.Series(rn(et)).corr(pd.Series(rn(et_pip)))), 3))
for w in (0.15, 0.25, 0.33):
    print(f"  two/et/et_pip = {round(1-2*w,2)}/{w}/{w}: {ev((1 - 2 * w) * rn(two) + w * rn(et) + w * rn(et_pip))}   two .5 / et {round(0.5-w,2)} / et_pip {w}: {ev(0.5 * rn(two) + (0.5 - w) * rn(et) + w * rn(et_pip))}", flush=True)
