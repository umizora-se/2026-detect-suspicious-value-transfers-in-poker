"""Evidence blend members on dev OOF: two-stage (shipped), extra_trees stage-1, GRU, binary family classifier."""
import numpy as np, pandas as pd, itertools
from config import WORK, DATA, SEED, FAMILIES
from stage2_experiment import stage2, ph, rel
from evidence import map5_from_scores
s1_base = np.load(WORK / "stage1_oof_seeds.npy")[1]; s1_et = np.load(WORK / "ranker_best_oof.npy")
_, comb = stage2(s1_base, K=12, trunc=10)
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
eo = pd.read_parquet(WORK / "evidence_dev_oof.parquet")[["pair_id", "hand_id", "oof", "oof_f"]]
d = ph[["pair_id", "hand_id"]].merge(eo, on=["pair_id", "hand_id"], how="left")
gru = pd.read_parquet(WORK / "seq_evidence_dev_oof.parquet")[["pair_id", "hand_id", "s_gru"]]
d = d.merge(gru, on=["pair_id", "hand_id"], how="left")
M = {"two": rn(comb), "et": rn(s1_et), "gru": rn(d.s_gru.fillna(0).values), "binf": rn(d.oof_f.fillna(0).values), "bin": rn(d.oof.fillna(0).values)}
def ev(s): return round(map5_from_scores(ph, s, rel), 4)
print("members alone:", {k: ev(v) for k, v in M.items()})
print("two+et 50/50 (v39):", ev(0.5 * M["two"] + 0.5 * M["et"]))
best = (0, None)
for wg in (0, 0.1, 0.2, 0.3):
    for wb in (0, 0.1, 0.2, 0.3):
        for we in (0.3, 0.4, 0.5, 0.6):
            wt = 1 - wg - wb - we
            if wt < 0.1: continue
            s = wt * M["two"] + we * M["et"] + wg * M["gru"] + wb * M["binf"]; v = ev(s)
            if v > best[0]: best = (v, (round(wt, 2), we, wg, wb))
print("best (w_two, w_et, w_gru, w_binf):", best)
for name, w in {"two/et/gru .4/.4/.2": (0.4, 0.4, 0.2, 0), "two/et/binf .4/.4/.2": (0.4, 0.4, 0, 0.2), "two/et/gru/binf .35/.35/.15/.15": (0.35, 0.35, 0.15, 0.15)}.items():
    print(f"{name:34s}", ev(w[0] * M["two"] + w[1] * M["et"] + w[2] * M["gru"] + w[3] * M["binf"]))
# per-family best weights for two/et
for f in FAMILIES:
    mk = (ph.behavior_family == f).values
    row = {we: round(map5_from_scores(ph[mk], ((1 - we) * M["two"] + we * M["et"])[mk], rel), 4) for we in (0.3, 0.5, 0.7)}
    print(f"  {f[:4]} two/et weight sweep:", row)
