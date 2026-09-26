"""Item 1: expand the stage-2 pair-consensus features and add prototype similarity. Paired on the same folds."""
import numpy as np, pandas as pd, time
import stage2_experiment as S
from stage2_experiment import stage2, ph, rel
from evidence import CONS_PROPS, FEATS, map5_from_scores
from config import WORK, SEED
t = time.time()
s1 = np.load(WORK / "stage1_oof_seeds.npy")[1]; et = np.load(WORK / "ranker_best_oof.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
SC = [c for c in ["s_pu", "s_pu_coor", "s_pu_dire", "s_pu_soft", "s_gru"] if c in ph.columns]
EXTRA = ["polA_surprise", "polA_passive", "polA_fold", "pol_surprise", "pol_surprise_max", "pol_passive_vs_partner", "pol_fold_vs_partner",
         "pol_aggr_vs_partner", "v_call", "v_fold", "v_raise", "loser_net", "contrib_sum", "n_act", "chen_max", "chen_min", "loser_chen",
         "winner_chen", "stack_min", "aggr_amt", "max_amt", "o_fold", "hu_actn", "board_n", "hr_gap"] + SC
EXTRA = [c for c in EXTRA if c in ph.columns and c not in CONS_PROPS]


def make_consensus(props, proto=False, weighted=False):
    def consensus(df):
        out, names = {}, []
        d = df
        if weighted or proto:
            # rank of each hand within its pair by the stage-1 score (1 = best)
            rk = d.groupby("pair_id")["s1"].rank(ascending=False, method="first")
        for c in props:
            grp = d.groupby("pair_id")[c]
            if weighted:
                w = 1.0 / rk.values; ws = pd.Series(w * d[c].values, index=d.index).groupby(d.pair_id).transform("sum"); wt = pd.Series(w, index=d.index).groupby(d.pair_id).transform("sum")
                loo = (ws - w * d[c].values) / np.maximum(wt - w, 1e-6)
            else:
                loo = (grp.transform("sum") - d[c]) / np.maximum(grp.transform("size") - 1, 1)
            sd = grp.transform("std") + 1e-6
            out["cz_" + c] = (d[c] - loo) / sd; out["cd_" + c] = -(d[c] - loo).abs(); names += ["cz_" + c, "cd_" + c]
            if proto:
                top = d[c].where(rk == 1).groupby(d.pair_id).transform("max")     # value of the pair's top-1 hand
                out["cp_" + c] = -((d[c] - top).abs() / sd); names.append("cp_" + c)
        if proto:
            out["cp_mean"] = np.mean([out["cp_" + c] for c in props], axis=0); names.append("cp_mean")
        return pd.DataFrame(out, index=d.index), names
    return consensus


configs = {"A: current 17": (CONS_PROPS, False, False),
           "B: +25 extra": (CONS_PROPS + EXTRA, False, False),
           "C: all FEATS": ([f for f in FEATS if ph[f].nunique() > 2] + SC, False, False),
           "D: current + prototype": (CONS_PROPS, True, False),
           "E: +extra + prototype": (CONS_PROPS + EXTRA, True, False),
           "F: current, rank-weighted": (CONS_PROPS, False, True),
           "G: +extra + proto + weighted": (CONS_PROPS + EXTRA, True, True)}
if __name__ == "__main__":
  for name, (props, proto, weighted) in configs.items():
      S.consensus = make_consensus(props, proto, weighted)
      r, two = stage2(s1, K=12, trunc=10)
      print(f"{name:30s} props={len(props):3d}  two={r['all']}  coor={r['coor']} dire={r['dire']} soft={r['soft']}  blend(ET .5)={ev(0.5 * rn(two) + 0.5 * rn(et))}  {time.time()-t:.0f}s", flush=True)
