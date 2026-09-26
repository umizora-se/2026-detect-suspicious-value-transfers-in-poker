"""PU set-up knobs that were fixed since the v4 era, re-tested on the v35 model (extra_trees 2000)."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
import experiments as E
from experiments import run, PARAMS, df, y
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
run("ET2000 thr0.3 unl0.3 pow0.5 pw0.5 (v35)", pseudo_pos=True, params=ET)
run("unl_weight 0.1", pseudo_pos=True, params=ET, unl_weight=0.1)
run("unl_weight 0.6", pseudo_pos=True, params=ET, unl_weight=0.6)
run("pos_pow 0.3", pseudo_pos=True, params=ET, pos_pow=0.3)
run("pos_pow 0.7", pseudo_pos=True, params=ET, pos_pow=0.7)
run("pseudo_w 0.25", pseudo_pos=True, params=ET, pseudo_w=0.25)
run("pseudo_w 1.0", pseudo_pos=True, params=ET, pseudo_w=1.0)
oof = pd.read_parquet(E.WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]]
s = df[["pid_a", "pid_b"]].merge(oof, on=["pid_a", "pid_b"], how="left").oof_risk.fillna(0)
for thr in (0.1, 0.2, 0.5):
    E.suspect = (df.grp == "unlabeled") & (s > thr)
    run(f"suspect thr {thr} (n={int(E.suspect.sum())})", pseudo_pos=True, params=ET)
