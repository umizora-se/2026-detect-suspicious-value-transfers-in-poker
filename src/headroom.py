"""Where is the evidence headroom? Detection vs ordering, by family and by number of planted hands; and how well do
family rankers transfer to an UNSEEN family (evaluation has other_coordination)."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from config import WORK, DATA, FAMILIES, SEED
from ranker_ablate import load, BASE
from evidence import map5_from_scores, ap_at_5, consensus
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
_, two = stage2(s1, K=12, trunc=10); best = 0.5 * rn(two) + 0.5 * rn(et)
d = ph[["pair_id", "hand_id", "behavior_family", "y", "started_at"]].assign(s=best).sort_values(["pair_id", "s", "started_at"], ascending=[True, False, True])
d["rk"] = d.groupby("pair_id").cumcount() + 1
n_ev = d.groupby("pair_id").y.sum()
rows = []
for pid, grp in d.groupby("pair_id"):
    hands = grp.hand_id.tolist(); relv = rel[pid]
    ap5 = ap_at_5(hands[:5], relv); rec5 = sum(h in relv for h in hands[:5]) / min(len(relv), 5)
    rec12 = sum(h in relv for h in hands[:12]) / min(len(relv), 5)
    # oracle: perfect ordering of what is inside the top-12
    inside = [h for h in hands[:12] if h in relv]; oracle12 = ap_at_5(inside + [h for h in hands[:12] if h not in relv], relv)
    rows.append((pid, grp.behavior_family.iloc[0], len(relv), ap5, rec5, rec12, oracle12))
r = pd.DataFrame(rows, columns=["pair_id", "fam", "n_ev", "ap5", "rec5", "rec12", "oracle12"])
print(f"overall: MAP@5 {r.ap5.mean():.4f}  recall@5 {r.rec5.mean():.4f}  recall@12 {r.rec12.mean():.4f}  oracle-order-top12 {r.oracle12.mean():.4f}")
print("  -> ordering loss (oracle12 - MAP) =", round(r.oracle12.mean() - r.ap5.mean(), 4), "  detection loss (1 - oracle12) =", round(1 - r.oracle12.mean(), 4))
print(r.groupby("fam")[["ap5", "rec5", "rec12", "oracle12"]].mean().round(4).to_string())
print(r.groupby("n_ev")[["ap5", "rec5", "rec12", "oracle12"]].agg(["mean", "size"]).round(3).to_string())
print("pairs with AP@5 == 1:", int((r.ap5 == 1).sum()), " < 0.5:", int((r.ap5 < 0.5).sum()), " of", len(r))
# ---- transfer to an unseen family: leave-one-family-out for the stage-1 ranker
X = ph[F].values.astype(np.float32); y = ph.y.values.astype(int); fam = ph.behavior_family.values
def fit(mask, params, sd):
    idx = np.where(mask)[0]; idx = idx[np.argsort(g[idx], kind="stable")]; _, cnt = np.unique(g[idx], return_counts=True)
    return lgb.LGBMRanker(**{**params, "random_state": sd}).fit(X[idx], y[idx], group=cnt)
ET = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
print("\n-- unseen family (held out entirely): MAP@5 on the held-out family's pairs")
for held in FAMILIES:
    seen = [f for f in FAMILIES if f != held]; te = fam == held
    gen = np.mean([fit(fam != held, ET, sd).predict(X[te]) for sd in (SEED, 7, 2024)], axis=0)
    famavg = np.mean([np.mean([fit(fam == f, ET, sd).predict(X[te]) for sd in (SEED, 7, 2024)], axis=0) for f in seen], axis=0)
    gt = ph[te]; rr = {k: rel[k] for k in gt.pair_id.unique()}
    rn_t = lambda v: pd.Series(v).groupby(gt.pair_id.values).rank(pct=True).values
    print(f"  held-out {held:22s} general(2 fam) {map5_from_scores(gt, gen, rr):.4f}   mean of 2 family rankers {map5_from_scores(gt, famavg, rr):.4f}   "
          f"rank-avg {map5_from_scores(gt, 0.5 * rn_t(gen) + 0.5 * rn_t(famavg), rr):.4f}   (own-family in-distribution ref: {map5_from_scores(gt, et[te], rr):.4f})", flush=True)
