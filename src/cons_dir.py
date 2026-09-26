"""Direction-carrying consensus properties: do a pair's evidence hands share WHO lost / led / showed down?"""
import os; os.environ["EV_DIR"] = "1"
import numpy as np, pandas as pd
from config import WORK, SEED, FAMILIES
from ranker_ablate import load, cv, BASE
from evidence import CONS_PROPS, DIR_FEATS, map5_from_scores
import stage2_experiment as S
from cons_expand import make_consensus
ph, rel, F, RELF = load(); print("features", len(F), flush=True)
S.ph = ph   # stage2() reads the module-level frame; replace it with the one that carries the direction columns
S3 = (SEED, 7, 2024)
r, s1 = cv(ph, rel, F, seeds=S3); print("stage1 base (+dir feats as ranker inputs):", r, flush=True)
r, et = cv(ph, rel, F, params={**BASE, "extra_trees": True, "colsample_bytree": 0.5}, seeds=S3); print("stage1 ET:", r, flush=True)
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
from stage2_experiment import stage2
for name, props in {"CONS (18)": CONS_PROPS, "+a_lost": CONS_PROPS + ["a_lost"], "+a_first": CONS_PROPS + ["a_first"], "+a_sd": CONS_PROPS + ["a_sd"],
                    "+a_folded": CONS_PROPS + ["a_folded"], "+all dir": CONS_PROPS + DIR_FEATS}.items():
    S.consensus = make_consensus(props)
    out = []
    for seeds in ((SEED,), (11, 99, 3)):
        rr, two = stage2(s1, K=12, trunc=10, seeds=seeds); out.append((rr["all"], ev(0.5 * rn(two) + 0.5 * rn(et))))
    print(f"{name:12s} two/blend seed42 {out[0]}  seeds(11,99,3) {out[1]}", flush=True)
