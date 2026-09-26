"""Agreement-rate statistic for binary consensus properties (fraction of the other shortlisted hands with the same value),
in addition to / instead of the z-score and abs-diff forms."""
import numpy as np, pandas as pd
from config import WORK, SEED
from ranker_ablate import load
from evidence import CONS_PROPS, DIR_FEATS, map5_from_scores
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load(); S.ph = ph
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
BIN = [c for c in CONS_PROPS if ph[c].nunique() <= 2]
print("binary props:", BIN, flush=True)


def make(mode):
    def consensus(df):
        out, names = {}, []
        for c in CONS_PROPS:
            grp = df.groupby("pair_id")[c]
            loo = (grp.transform("sum") - df[c]) / np.maximum(grp.transform("size") - 1, 1); sd = grp.transform("std") + 1e-6
            if c in BIN and mode in ("agree", "both"):
                agree = np.where(df[c] > 0.5, loo, 1 - loo)          # share of the other hands that share this hand's value
                out["ca_" + c] = agree; names.append("ca_" + c)
                if mode == "agree":
                    continue
            out["cz_" + c] = (df[c] - loo) / sd; out["cd_" + c] = -(df[c] - loo).abs(); names += ["cz_" + c, "cd_" + c]
        if mode in ("agree", "both"):
            out["ca_mean"] = np.mean([out["ca_" + c] for c in BIN], axis=0); names.append("ca_mean")
        return pd.DataFrame(out, index=df.index), names
    return consensus


for mode in ("z (current)", "agree", "both"):
    S.consensus = make(mode); out = []
    for seeds in ((SEED,), (11, 99, 3)):
        r, two = stage2(s1, K=12, trunc=10, seeds=seeds); out.append((r["all"], ev(0.5 * rn(two) + 0.5 * rn(et))))
    print(f"{mode:12s} (two, blend): {out[0]}  {out[1]}", flush=True)
