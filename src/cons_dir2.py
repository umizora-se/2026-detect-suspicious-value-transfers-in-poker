"""Direction properties in the consensus only (not as stage-1 ranker inputs)."""
import os; os.environ["EV_DIR"] = "1"
import numpy as np, pandas as pd
from config import WORK, SEED
from ranker_ablate import load, cv, BASE
from evidence import CONS_PROPS, DIR_FEATS, map5_from_scores
import stage2_experiment as S
from stage2_experiment import stage2
from cons_expand import make_consensus
ph, rel, F, RELF = load(); S.ph = ph
F0 = [f for f in F if f not in DIR_FEATS]
S3 = (SEED, 7, 2024)
r, s1 = cv(ph, rel, F0, seeds=S3); print("stage1 base (no dir inputs):", r, flush=True)
r, et = cv(ph, rel, F0, params={**BASE, "extra_trees": True, "colsample_bytree": 0.5}, seeds=S3); print("stage1 ET (no dir inputs):", r, flush=True)
np.save(WORK / "s1_base_nodir.npy", s1); np.save(WORK / "s1_et_nodir.npy", et)
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
S.F = F0   # stage2 builds its feature matrix from S.F + consensus columns
for name, props in {"CONS (18)": CONS_PROPS, "+all dir": CONS_PROPS + DIR_FEATS, "+a_lost +a_folded": CONS_PROPS + ["a_lost", "a_folded"]}.items():
    S.consensus = make_consensus(props); out = []
    for seeds in ((SEED,), (11, 99, 3)):
        rr, two = stage2(s1, K=12, trunc=10, seeds=seeds); out.append((rr["all"], ev(0.5 * rn(two) + 0.5 * rn(et)), ev(0.6 * rn(two) + 0.4 * rn(et))))
    print(f"{name:18s} (two, blend.5, blend.4) seed42 {out[0]}  seeds(11,99,3) {out[1]}", flush=True)
