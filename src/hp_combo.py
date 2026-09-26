"""Combine the small positive tweaks around ET2000 and measure seed noise of the quick metric."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import pandas as pd
from experiments import run, PARAMS
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
for name, p in {"ET2000 seed7": {**ET, "random_state": 7},
                "ET lambda1 seed7": {**ET, "reg_lambda": 1.0, "random_state": 7},
                "ET l1 cs0.8": {**ET, "reg_lambda": 1.0, "colsample_bytree": 0.8},
                "ET l1 cs0.8 3000": {**ET, "reg_lambda": 1.0, "colsample_bytree": 0.8, "n_estimators": 3000},
                "ET l1 cs0.8 3000 ps5": {**ET, "reg_lambda": 1.0, "colsample_bytree": 0.8, "n_estimators": 3000, "path_smooth": 5.0},
                "ET l1 cs0.8 3000 ps5 bn0.5": {**ET, "reg_lambda": 1.0, "colsample_bytree": 0.8, "n_estimators": 3000, "path_smooth": 5.0, "feature_fraction_bynode": 0.5},
                "ET l1 3000 seed7": {**ET, "reg_lambda": 1.0, "n_estimators": 3000, "random_state": 7}}.items():
    run(name, pseudo_pos=True, params=p)
