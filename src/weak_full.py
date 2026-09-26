"""Full evidence pipeline effect of the weak-positive stage 1: stage 2 (new consensus) + blend with the extra_trees set."""
import numpy as np, pandas as pd
import stage2_experiment as S
from stage2_experiment import stage2, ph, rel
from evidence import CONS_PROPS, map5_from_scores
from cons_expand import make_consensus
from config import WORK, SEED
S.consensus = make_consensus(CONS_PROPS)     # includes pol_fold_vs_partner now
et = np.load(WORK / "ranker_best_oof.npy"); g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
for name, fn in {"base (shipped)": "weak_base_no_weak.npy", "base + weak K5 w1.0": "weak_base_+_weak_K5_w10.npy", "base + weak K5 w0.3": "weak_base_+_weak_K5_w03.npy"}.items():
    s1 = np.load(WORK / fn)
    for seeds in ((SEED,), (11, 99, 3)):
        r, two = stage2(s1, K=12, trunc=10, seeds=seeds)
        print(f"{name:22s} s2seeds={str(seeds):12s} stage1={ev(s1)}  two={r['all']}  blend(et .5)={ev(0.5 * rn(two) + 0.5 * rn(et))}  blend(et .4)={ev(0.6 * rn(two) + 0.4 * rn(et))}", flush=True)
