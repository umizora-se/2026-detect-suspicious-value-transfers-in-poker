"""Task 5: heuristic detection of the undisclosed 4th family (other_coordination).

A pair is flagged when its partner-vs-other behavioural divergence (z-scored per
shared-hand bin against unlabelled development pairs) is extreme, while the
supervised risk is low and no disclosed family is confidently predicted.
Flagged pairs get predicted_behavior='other_coordination' (excluded from
BehaviorMAP, so it cannot hurt the three disclosed families) and a modest
risk floor. There are no labels to validate this locally; it is meant for a
single leaderboard test.
"""
import numpy as np
import pandas as pd
import polars as pl
from config import WORK, FAMILIES

BINS = [38, 50, 65, 80, 100, 130, 200, 100000]


def divergence(pairs: pd.DataFrame, ref: pd.DataFrame, cols):
    ref = ref.copy(); pairs = pairs.copy()
    ref["sb"] = pd.cut(ref.shared, BINS, right=False); pairs["sb"] = pd.cut(pairs.shared, BINS, right=False)
    mu = ref.groupby("sb", observed=True)[cols].mean(); sd = ref.groupby("sb", observed=True)[cols].std() + 1e-9
    z = (pairs[cols].values - mu.reindex(pairs.sb).values) / sd.reindex(pairs.sb).values
    return np.nansum(z ** 2, axis=1)


def flag_other(ev: pd.DataFrame, feats_eval: pd.DataFrame, q=0.995, pmax_thr=0.9, risk_thr=0.3, floor=0.25):
    """ev: eval frame with pid_a, pid_b, shared, risk_score, p_<family>. Returns (mask, div)."""
    dev = pl.read_parquet(WORK / "pairs_development.parquet").to_pandas()
    oof = pd.read_parquet(WORK / "dev_oof_v4.parquet")[["pid_a", "pid_b", "grp", "oof_risk"]]
    dev = dev.merge(oof, on=["pid_a", "pid_b"], how="left")
    cols = [c for c in dev.columns if c.startswith("vd_") and c.endswith(("_max", "_min"))]
    ref = dev[(dev.grp == "unlabeled") & (dev.oof_risk < 0.2)]
    thr = np.quantile(divergence(ref, ref, cols), q)
    e = ev.copy() if all(c in ev.columns for c in cols) else ev.merge(feats_eval[["pid_a", "pid_b"] + cols], on=["pid_a", "pid_b"], how="left")
    div = divergence(e, ref, cols)
    pmax = e[["p_" + f for f in FAMILIES]].max(1).values
    mask = (div > thr) & (pmax < pmax_thr) & (e.risk_score.values < risk_thr)
    # sanity on development: how many known positives / unlabelled would be flagged with the same rule
    dd = dev.merge(pd.read_parquet(WORK / "dev_oof_v4.parquet")[["pid_a", "pid_b"] + ["p_" + f for f in FAMILIES]], on=["pid_a", "pid_b"], how="left")
    ddiv = divergence(dd, ref, cols); dpmax = dd[["p_" + f for f in FAMILIES]].max(1).values
    dmask = (ddiv > thr) & (dpmax < pmax_thr) & (dd.oof_risk.values < risk_thr)
    print(f"other_coordination rule: thr={thr:.1f}; eval flagged={int(mask.sum())}; dev flagged: pos={int((dmask & (dd.grp=='pos')).sum())}, "
          f"hardneg={int((dmask & (dd.grp=='hardneg')).sum())}, unlabeled={int((dmask & (dd.grp=='unlabeled')).sum())}")
    return mask, div, floor
