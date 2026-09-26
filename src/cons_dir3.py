"""More direction/type properties as single additions to the 22-property consensus (2 stage-2 seed sets)."""
import numpy as np, pandas as pd
from config import WORK, SEED
from ranker_ablate import load
from evidence import CONS_PROPS, DIR_MORE, map5_from_scores
import stage2_experiment as S
from stage2_experiment import stage2
from cons_expand import make_consensus
ph, rel, F, RELF = load(); S.ph = ph
print("present:", [c for c in DIR_MORE if c in ph.columns], flush=True)
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
def score(props):
    S.consensus = make_consensus(props); out = []
    for seeds in ((SEED,), (11, 99, 3)):
        _, two = stage2(s1, K=12, trunc=10, seeds=seeds); out.append(ev(0.5 * rn(two) + 0.5 * rn(et)))
    return out
base = score(CONS_PROPS); print("CONS22:", base, flush=True)
good = []
for c in DIR_MORE:
    r = score(CONS_PROPS + [c]); flag = "BETTER" if min(r[0] - base[0], r[1] - base[1]) > 0.002 else ""
    print(f"  +{c:16s} {r} {flag}", flush=True)
    if flag: good.append(c)
if good:
    print("+all BETTER:", good, score(CONS_PROPS + good), flush=True)
print("+all DIR_MORE:", score(CONS_PROPS + DIR_MORE), flush=True)
