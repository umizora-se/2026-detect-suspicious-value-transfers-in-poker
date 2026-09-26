"""Confirm family-specific consensus subsets on two stage-2 seed sets (per family, stage 2 is trained per family already,
so a per-family property set just means a per-family consensus feature matrix)."""
import numpy as np, pandas as pd
from config import WORK, SEED, FAMILIES
from ranker_ablate import load
from evidence import CONS_PROPS, map5_from_scores
import stage2_experiment as S
from stage2_experiment import stage2
from cons_expand import make_consensus
ph, rel, F, RELF = load(); S.ph = ph
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s, m=None: round(map5_from_scores(ph if m is None else ph[m], s if m is None else s[m], rel), 4)
REMOVE = {"coordinated_isolation": ["pol_fold_vs_partner"], "directed_transfer": ["aggr_sum"], "soft_play": ["a_sd"]}
REMOVE2 = {"coordinated_isolation": ["pol_fold_vs_partner"], "directed_transfer": ["aggr_sum", "hu_ab", "checkdown"], "soft_play": ["a_sd", "players_at_showdown", "pol_fold_vs_partner"]}
def fam_consensus(remove):
    base = {f: make_consensus([p for p in CONS_PROPS if p not in remove.get(f, [])]) for f in FAMILIES}
    def consensus(df):
        # stage2() calls consensus on the whole shortlist frame; compute per family and align columns (missing -> 0)
        parts, names = [], set()
        for f in FAMILIES:
            m = df.behavior_family == f
            if m.any():
                C, nm = base[f](df[m]); parts.append(C); names |= set(nm)
        C = pd.concat(parts).reindex(df.index); names = sorted(names)
        return C.reindex(columns=names).fillna(0.0), names
    return consensus
for name, cons in {"shared 22 (current)": make_consensus(CONS_PROPS), "family-specific (1 removal each)": fam_consensus(REMOVE), "family-specific (3 removals)": fam_consensus(REMOVE2)}.items():
    S.consensus = cons; out = []
    for seeds in ((SEED,), (11, 99, 3)):
        _, two = stage2(s1, K=12, trunc=10, seeds=seeds); bl = 0.5 * rn(two) + 0.5 * rn(et)
        out.append({"all": ev(bl), **{f[:4]: ev(bl, (ph.behavior_family == f).values) for f in FAMILIES}})
    print(f"{name:34s} seed42 {out[0]}\n{'':34s} s(11,99,3) {out[1]}", flush=True)
