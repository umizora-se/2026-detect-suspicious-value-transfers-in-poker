"""(a) Can the family classifier's confidence flag an UNSEEN family (leave-one-family-out)?
   (b) Greedy coherent top-5 selection over the top-12: score + lambda * agreement with already-selected hands."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from config import WORK, FAMILIES, SEED
from train_pair import load_dev
df = load_dev(); feats = json.load(open(WORK / "feats.json")); pos = df[df.grp == "pos"].reset_index(drop=True)
Xp = pos[feats].values.astype(np.float32); fam = pos.behavior_family.values
print("(a) family-classifier max prob on a held-out family (never in training) vs seen families:")
for held in FAMILIES:
    seen = [f for f in FAMILIES if f != held]; tr = np.isin(fam, seen)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=10, colsample_bytree=0.6, n_jobs=6, verbose=-1, random_state=SEED).fit(Xp[tr], fam[tr])
    p_held = m.predict_proba(Xp[~tr]).max(1)
    # seen-family confidence measured out-of-fold within the two seen families
    from sklearn.model_selection import StratifiedKFold
    p_seen = np.zeros(tr.sum()); Xs, ys = Xp[tr], fam[tr]
    for a, b in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xs, ys):
        p_seen[b] = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=10, colsample_bytree=0.6, n_jobs=6, verbose=-1, random_state=SEED).fit(Xs[a], ys[a]).predict_proba(Xs[b]).max(1)
    print(f"  held-out {held:22s} max-prob quantiles held-out {np.round(np.quantile(p_held, [0.1, 0.5, 0.9]), 3)}  seen {np.round(np.quantile(p_seen, [0.1, 0.5, 0.9]), 3)}   frac held-out < 0.9: {(p_held < 0.9).mean():.2f}  seen < 0.9: {(p_seen < 0.9).mean():.2f}", flush=True)

print("\n(b) greedy coherent selection over the top-12:")
from ranker_ablate import load
from evidence import map5_from_scores, ap_at_5, consensus
import stage2_experiment as S
from stage2_experiment import stage2
ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy")
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
_, two = stage2(s1, K=12, trunc=10); best = 0.5 * rn(two) + 0.5 * rn(et)
PROPS = ["a_lost", "a_first", "a_sd", "a_folded", "hu_ab", "both_sd", "one_won", "checkdown", "has_board"]
d = ph[["pair_id", "hand_id", "started_at"] + PROPS].assign(s=best).sort_values(["pair_id", "s", "started_at"], ascending=[True, False, True])
d["rk"] = d.groupby("pair_id").cumcount() + 1; top = d[d.rk <= 12]
def greedy(lam, k_pool=12):
    aps = []
    for pid, grp in top.groupby("pair_id"):
        P = grp[PROPS].values; sc = grp.s.values; hands = grp.hand_id.tolist(); n = len(hands)
        # score in [0,1]: within-pool rank
        base = 1 - np.arange(n) / max(n - 1, 1)
        chosen = [0]
        while len(chosen) < min(5, n):
            agree = np.array([np.mean([(P[i] == P[j]).mean() for j in chosen]) for i in range(n)])
            cand = [i for i in range(n) if i not in chosen]
            i_best = max(cand, key=lambda i: base[i] + lam * agree[i]); chosen.append(i_best)
        aps.append(ap_at_5([hands[i] for i in chosen], rel[pid]))
    return round(float(np.mean(aps)), 4)
for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8):
    print(f"  lambda={lam}: MAP@5 {greedy(lam)}", flush=True)
