"""Attention-MIL v2: + hand-PU scores as inputs (OOF for the hand-PU training pairs), larger unlabelled sample, 3 seeds,
and out-of-fold scores for the FULL development population so the blend can be judged on AP_clean like every other change."""
import time, numpy as np, pandas as pd, polars as pl, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from config import WORK, SEED
from evidence import load_pairhand, FEATS
from mil_model import MIL
t = time.time(); dev = torch.device("cuda"); rng = np.random.RandomState(SEED); L = 160
SC = ["s_pu", "s_pu_coor", "s_pu_dire", "s_pu_soft"]; INP = FEATS + SC; nf = len(INP)
d = pd.read_parquet(WORK / "dev_oof.parquet")[["pid_a", "pid_b", "grp", "fold", "oof_risk"]]
v26 = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]].rename(columns={"oof_risk": "r26"}); d = d.merge(v26, on=["pid_a", "pid_b"], how="left")
d["susp"] = (d.grp == "unlabeled") & (d.r26 > 0.3); d["pidx"] = np.arange(len(d))
unl = d[(d.grp == "unlabeled") & ~d.susp]
samp = pd.concat([unl.sample(6000, random_state=SEED), unl.nlargest(6000, "oof_risk")]).drop_duplicates(["pid_a", "pid_b"])
train_ids = set(d.pidx[d.grp != "unlabeled"]) | set(samp.pidx)
oofs = pl.scan_parquet(WORK / "handpu_train_oof.parquet").select(["pid_a", "pid_b", "hand_id"] + [pl.col(c).alias(c + "_oof") for c in SC]).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32)).collect()
hs = pl.scan_parquet(WORK / "handpu_dev_hands.parquet")

def chunk_tensor(lo, hi):
    """all dev candidate pairs of the table chunk -> (pidx array, XS, M)"""
    pairs = d    # load_pairhand inner-joins on the pair keys; the tid filter restricts to the chunk
    ph = load_pairhand("development", pairs, lo, hi).select(["pid_a", "pid_b", "hand_id", "started_at"] + FEATS)
    sc = hs.join(ph.select("pid_a", "pid_b", "hand_id").lazy(), on=["pid_a", "pid_b", "hand_id"]).collect()
    ph = ph.join(sc, on=["pid_a", "pid_b", "hand_id"], how="left").join(oofs, on=["pid_a", "pid_b", "hand_id"], how="left")
    ph = ph.with_columns([pl.coalesce(c + "_oof", c).fill_null(0.0).alias(c) for c in SC]).sort("pid_a", "pid_b", "started_at")
    key = ph.select("pid_a", "pid_b").to_pandas().merge(d[["pid_a", "pid_b", "pidx"]], on=["pid_a", "pid_b"], how="left").pidx.values
    X = np.nan_to_num(ph.select(INP).to_numpy().astype(np.float32)); del ph
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]; ends = np.r_[starts[1:], len(key)]
    XS = np.zeros((len(starts), L, nf), np.float32); M = np.zeros((len(starts), L), bool)
    for i, (s, e) in enumerate(zip(starts, ends)):
        k = min(e - s, L); sel = np.arange(s, e) if e - s <= L else np.sort(rng.choice(np.arange(s, e), L, replace=False)); XS[i, :k] = X[sel]; M[i, :k] = True
    return key[starts], XS, M

# pass 1: collect the training tensors (labelled + sampled unlabelled)
P_idx, XT, MT = [], [], []
for lo in range(0, 400, 50):
    ids, XS, M = chunk_tensor(lo, lo + 50); keep = np.isin(ids, list(train_ids)); P_idx.append(ids[keep]); XT.append(XS[keep]); MT.append(M[keep]); del XS, M
    print(f"chunk {lo}: train pairs so far {sum(len(x) for x in P_idx)}  {time.time()-t:.0f}s", flush=True)
P_idx = np.concatenate(P_idx); XT = np.concatenate(XT); MT = np.concatenate(MT)
meta = d.set_index("pidx").loc[P_idx]; y = (meta.grp == "pos").values.astype(np.float32); w = np.where(meta.grp == "unlabeled", 0.3, 1.0).astype(np.float32); fold = meta.fold.values
mu = XT[MT].mean(0); sd = XT[MT].std(0) + 1e-6; norm = lambda a: np.clip((a - mu) / sd, -6, 6).astype(np.float32)   # one global normaliser (features only, no labels)
XT = norm(XT)

def fit(tr, seed, epochs=30):
    torch.manual_seed(seed); xt, mt = torch.tensor(XT[tr]).to(dev), torch.tensor(MT[tr]).to(dev); yt, wt = torch.tensor(y[tr]).to(dev), torch.tensor(w[tr]).to(dev)
    pw = float(((1 - y[tr]) * w[tr]).sum() / max(y[tr].sum(), 1)) ** 0.5
    net = MIL(nf).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tr), device=dev)
        for b in range(0, len(tr), 64):
            j = perm[b:b + 64]; opt.zero_grad()
            (nn.functional.binary_cross_entropy_with_logits(net(xt[j], mt[j]), yt[j], reduction="none") * wt[j] * torch.where(yt[j] > 0, pw, 1.0)).mean().backward(); opt.step()
        sch.step()
    return net.eval()
def predict(nets, XS, M):
    out = np.zeros(len(XS))
    with torch.no_grad():
        for b in range(0, len(XS), 1024):
            x, m = torch.tensor(XS[b:b + 1024]).to(dev), torch.tensor(M[b:b + 1024]).to(dev); out[b:b + 1024] = np.mean([torch.sigmoid(n_(x, m)).cpu().numpy() for n_ in nets], axis=0)
    return out
SEEDS = {"A": (SEED, 7, 2024), "B": (11, 99, 3)}
models = {k: {f: [fit(np.where(fold != f)[0], sd) for sd in sds] for f in range(5)} for k, sds in SEEDS.items()}; print(f"models trained {time.time()-t:.0f}s", flush=True)
# pass 2: out-of-fold scores for every dev pair (training pairs: their held-out fold's models; others: all models)
score = {k: np.zeros(len(d)) for k in SEEDS}; train_fold = dict(zip(P_idx, fold))
for lo in range(0, 400, 50):
    ids, XS, M = chunk_tensor(lo, lo + 50); XS = norm(XS)
    for k in SEEDS:
        allp = np.mean([predict(models[k][f], XS, M) for f in range(5)], axis=0); s = allp.copy()
        tf = np.array([train_fold.get(i, -1) for i in ids])
        for f in range(5):
            mk = tf == f
            if mk.any(): s[mk] = predict(models[k][f], XS[mk], M[mk])
        score[k][ids] = s
    del XS, M; print(f"scored chunk {lo}  {time.time()-t:.0f}s", flush=True)
np.save(WORK / "mil2_oof.npy", np.vstack([score["A"], score["B"]])); torch.save({"mu": mu, "sd": sd, "INP": INP}, WORK / "mil2_norm.pt")
yy = (d.grp == "pos").values.astype(int); clean = ~d.susp.values; lab = (d.grp != "unlabeled").values; lg = d.oof_risk.values; rn = lambda v: pd.Series(v).rank(pct=True).values
def rep(name, s): print(f"{name:30s} AP_all {average_precision_score(yy, s):.4f}  AP_clean {average_precision_score(yy[clean], s[clean]):.4f}  AP_hardneg {average_precision_score(yy[lab], s[lab]):.4f}", flush=True)
rep("LightGBM OOF (dev_oof.parquet)", lg)
for k in SEEDS:
    rep(f"MIL seeds {k}", score[k])
    for wt_ in (0.1, 0.2, 0.3): rep(f"  blend w_MIL={wt_} (seeds {k})", (1 - wt_) * rn(lg) + wt_ * rn(score[k]))
