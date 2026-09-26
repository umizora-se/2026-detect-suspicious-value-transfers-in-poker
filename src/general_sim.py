"""Item 1: add a GENERAL extra_trees ranker (all families) to the evidence blend. Simulate an unknown-family fraction f:
known pairs get the correct-family blend; unknown pairs get the WRONG-family blend (confident misrouting), each with the
general ranker mixed in at weight w. Choose w by expected MAP(f, w)."""
import numpy as np, pandas as pd, lightgbm as lgb
from config import WORK, FAMILIES, SEED
from ranker_ablate import load, cv, BASE
from evidence import map5_from_scores, consensus
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
S3 = (SEED, 7, 2024); ET = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
g = ph.pair_id.values; fam = ph.behavior_family.values; y = ph.y.values.astype(int); X = ph[F].values.astype(np.float32)
rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy"); _, two = stage2(s1, K=12, trunc=10)
cur = 0.5 * rn(two) + 0.5 * rn(et)
r, gen = cv(ph, rel, F, params=ET, per_family=False, seeds=S3); print("general ET ranker alone:", r, flush=True)
np.save(WORK / "s1_gen_et.npy", gen)
def fit(mask, sd):
    idx = np.where(mask)[0]; idx = idx[np.argsort(g[idx], kind="stable")]; _, cnt = np.unique(g[idx], return_counts=True)
    return lgb.LGBMRanker(**{**ET, "random_state": sd}).fit(X[idx], y[idx], group=cnt)
# wrong-family score for each pair: mean of the OTHER families' rankers (trained without this family's pairs -> OOF-like)
wrong = np.zeros(len(ph)); gen_lofo = np.zeros(len(ph))
for held in FAMILIES:
    te = fam == held
    wrong[te] = np.mean([np.mean([fit(fam == f, sd).predict(X[te]) for sd in S3], axis=0) for f in FAMILIES if f != held], axis=0)
    gen_lofo[te] = np.mean([fit(fam != held, sd).predict(X[te]) for sd in S3], axis=0)
ev = lambda s: map5_from_scores(ph, s, rel)
print(f"known-family current blend {ev(cur):.4f} | unknown-family: wrong-family rankers {ev(rn(wrong)):.4f}, general(LOFO) {ev(rn(gen_lofo)):.4f}")
print(f"{'w_general':>10s} {'known':>8s} {'unknown':>8s} " + " ".join(f"f={f:.2f}" for f in (0.05, 0.1, 0.15, 0.2, 0.3)))
for w in (0.0, 0.2, 0.3, 0.4, 0.5):
    known = ev((1 - w) * cur + w * rn(gen)); unk = ev((1 - w) * rn(wrong) + w * rn(gen_lofo))
    print(f"{w:10.1f} {known:8.4f} {unk:8.4f} " + " ".join(f"{(1-f)*known + f*unk:.4f}" for f in (0.05, 0.1, 0.15, 0.2, 0.3)), flush=True)
