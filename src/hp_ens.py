"""extra_trees / leaves7 under the shipped suspect set (dev_oof_v26, 0.3) and rank-average ensembles of the OOFs."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from experiments import run, PARAMS, y
L15 = {**PARAMS, "num_leaves": 15, "n_estimators": 1000}
b, _ = run("base", pseudo_pos=True, params=L15)
et, _ = run("extra_trees", pseudo_pos=True, params={**L15, "extra_trees": True})
et2, _ = run("extra_trees 2000 trees", pseudo_pos=True, params={**L15, "extra_trees": True, "n_estimators": 2000})
l7, _ = run("leaves7 2000", pseudo_pos=True, params={**L15, "num_leaves": 7, "n_estimators": 2000})
etl7, _ = run("extra_trees leaves7 2000", pseudo_pos=True, params={**L15, "extra_trees": True, "num_leaves": 7, "n_estimators": 2000})
rn = lambda v: pd.Series(v).rank(pct=True).values
for name, s in [("avg(base, et)", rn(b) + rn(et)), ("avg(base, et, l7)", rn(b) + rn(et) + rn(l7)), ("avg(et, l7)", rn(et) + rn(l7)), ("avg(base, et2)", rn(b) + rn(et2))]:
    print(f"{name:24s} AP_all {average_precision_score(y, s):.4f}")
