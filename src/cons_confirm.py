import numpy as np, pandas as pd
import stage2_experiment as S
from stage2_experiment import stage2, ph, rel
from evidence import CONS_PROPS, map5_from_scores
from cons_expand import make_consensus
from config import WORK, SEED
s1 = np.load(WORK / "stage1_oof_seeds.npy")[1]; et = np.load(WORK / "ranker_best_oof.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
for name, props in {"current 17": CONS_PROPS, "+pol_fold_vs_partner": CONS_PROPS + ["pol_fold_vs_partner"], "+s_pu_soft": CONS_PROPS + ["s_pu_soft"],
                    "+both": CONS_PROPS + ["pol_fold_vs_partner", "s_pu_soft"]}.items():
    S.consensus = make_consensus(props)
    for seeds in ((SEED,), (SEED, 7, 2024), (11, 99, 3)):
        r, two = stage2(s1, K=12, trunc=10, seeds=seeds)
        print(f"{name:22s} s2seeds={str(seeds):16s} two={r['all']}  blend={round(map5_from_scores(ph, 0.5 * rn(two) + 0.5 * rn(et), rel), 4)}", flush=True)
