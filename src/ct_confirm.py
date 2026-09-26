"""(1) collusion-table pair features under the shipped extra_trees configuration and a second seed;
   (2) per-hand collusion values as evidence-ranker features and as consensus properties."""
import sys; sys.argv = ["x", "quick", "dev_oof_v26.parquet", "0.3"]
import numpy as np, pandas as pd, polars as pl
import experiments as E
from experiments import run, PARAMS, df, feats
from config import WORK, SEED, FAMILIES
ct = pl.read_parquet(WORK / "ct_development.parquet").to_pandas(); CT = [c for c in ct.columns if c.startswith("ct_")]
d = df.merge(ct, on=["pid_a", "pid_b"], how="left"); Xct = d[feats + CT].values.astype(np.float32)
ET = {**PARAMS, "num_leaves": 15, "n_estimators": 2000, "extra_trees": True}
X0 = E.X
for sd in (SEED, 7):
    E.X = X0; run(f"ET2000 seed{sd}", pseudo_pos=True, params={**ET, "random_state": sd})
    E.X = Xct; run(f"ET2000 + ct seed{sd}", pseudo_pos=True, params={**ET, "random_state": sd})
E.X = X0
# ---- evidence side
from ranker_ablate import load, cv, BASE
from evidence import map5_from_scores, CONS_PROPS
import stage2_experiment as S
from stage2_experiment import stage2
from cons_expand import make_consensus
ph, rel, F, RELF = load()
hc = pl.read_parquet(WORK / "ct_hand.parquet").select("hand_id", "pid_a", "pid_b", "mutual", "selfharm", "mi", "c_ab", "c_ba", "mi_a", "mi_b").to_pandas()
hc = hc.rename(columns={c: "cth_" + c for c in ("mutual", "selfharm", "mi", "c_ab", "c_ba", "mi_a", "mi_b")})
ph2 = ph.merge(hc, on=["hand_id", "pid_a", "pid_b"], how="left"); HC = [c for c in hc.columns if c.startswith("cth_")]
print("hand ct missing:", int(ph2[HC].isna().any(axis=1).sum())); ph2[HC] = ph2[HC].fillna(0.0)
ph2["cth_dir_max"] = ph2[["cth_c_ab", "cth_c_ba"]].max(axis=1); ph2["cth_a_benefits"] = (ph2.cth_c_ba > ph2.cth_c_ab).astype(float); HC += ["cth_dir_max", "cth_a_benefits"]
S.ph = ph2; S3 = (SEED, 7, 2024); ETr = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
g = ph2.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values; ev = lambda s: round(map5_from_scores(ph2, s, rel), 4)
r0, s1 = cv(ph2, rel, F, seeds=S3); r1, s1c = cv(ph2, rel, F + HC, seeds=S3); print("stage1 base:", r0, " +cth:", r1, flush=True)
e0, et = cv(ph2, rel, F, params=ETr, seeds=S3); e1, etc = cv(ph2, rel, F + HC, params=ETr, seeds=S3); print("stage1 ET:", e0, " +cth:", e1, flush=True)
for name, (s1x, etx, Fx, props) in {"current": (s1, et, F, CONS_PROPS), "cth as ranker feats": (s1c, etc, F + HC, CONS_PROPS),
                                     "cth as consensus props": (s1, et, F, CONS_PROPS + ["cth_mutual", "cth_mi", "cth_a_benefits"]),
                                     "both": (s1c, etc, F + HC, CONS_PROPS + ["cth_mutual", "cth_mi", "cth_a_benefits"])}.items():
    S.F = Fx; S.consensus = make_consensus(props); out = []
    for seeds in ((SEED,), (11, 99, 3)):
        _, two = stage2(s1x, K=12, trunc=10, seeds=seeds); out.append(ev(0.5 * rn(two) + 0.5 * rn(etx)))
    print(f"{name:24s} blend MAP@5 seed42 {out[0]}  seeds(11,99,3) {out[1]}", flush=True)
