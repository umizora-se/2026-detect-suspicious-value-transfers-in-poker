"""Attention-MIL pair model (Ilse et al. 2018): pair risk learned directly from the SET of per-hand feature vectors.
Stage 1 = dev CV on positives + hard negatives + a sample of unlabelled pairs, compared/blended with the LightGBM OOF."""
import sys, time, numpy as np, pandas as pd, polars as pl, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from config import WORK, SEED
from evidence import load_pairhand, FEATS
t = time.time(); dev = torch.device("cuda"); rng = np.random.RandomState(SEED)
d = pd.read_parquet(WORK / "dev_oof.parquet")[["pid_a", "pid_b", "grp", "fold", "oof_risk"]]
v26 = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "oof_risk"]].rename(columns={"oof_risk": "r26"}); d = d.merge(v26, on=["pid_a", "pid_b"], how="left")
susp = (d.grp == "unlabeled") & (d.r26 > 0.3)
unl = d[(d.grp == "unlabeled") & ~susp]
# unlabelled sample: half random, half the hardest (highest current risk) so the model sees the confusable region
samp = pd.concat([unl.sample(3000, random_state=SEED), unl.nlargest(3000, "oof_risk")]).drop_duplicates(["pid_a", "pid_b"])
P = pd.concat([d[d.grp != "unlabeled"], samp]).reset_index(drop=True); P["pidx"] = np.arange(len(P))
print("pairs:", P.grp.value_counts().to_dict(), flush=True)
parts = []
for lo in range(0, 400, 50):
    parts.append(load_pairhand("development", P, lo, lo + 50).select(["pid_a", "pid_b", "hand_id", "started_at"] + FEATS).to_pandas())
H = pd.concat(parts, ignore_index=True).merge(P[["pid_a", "pid_b", "pidx"]], on=["pid_a", "pid_b"]); print("hands", len(H), f"{time.time()-t:.0f}s", flush=True)
X = H[FEATS].values.astype(np.float32); X = np.nan_to_num(X)
L = 160; n = len(P); nf = len(FEATS)
order = H.sort_values(["pidx", "started_at"]).index.values; H = H.loc[order]; X = X[order]
idx = H.pidx.values; starts = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]; ends = np.r_[starts[1:], len(idx)]
XS = np.zeros((n, L, nf), np.float32); M = np.zeros((n, L), bool)
for s, e in zip(starts, ends):
    p = idx[s]; k = min(e - s, L); sel = np.arange(s, e) if e - s <= L else np.sort(rng.choice(np.arange(s, e), L, replace=False))
    XS[p, :k] = X[sel]; M[p, :k] = True
y = (P.grp == "pos").values.astype(np.float32); w = np.where(P.grp == "unlabeled", 0.3, 1.0).astype(np.float32); fold = P.fold.values
np.savez_compressed(WORK / "mil_dev.npz", XS=XS, M=M, y=y, w=w, fold=fold); print("tensor", XS.shape, f"{time.time()-t:.0f}s", flush=True)


class MIL(nn.Module):
    def __init__(self, nf, dm=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nf, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, dm), nn.ReLU())
        self.att_v = nn.Linear(dm, 32); self.att_u = nn.Linear(dm, 32); self.att_w = nn.Linear(32, 1)
        self.head = nn.Sequential(nn.Linear(3 * dm + 1, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(self, x, m):
        h = self.enc(x); a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1).masked_fill(~m, -1e4)
        a = torch.softmax(a, -1).unsqueeze(-1); att = (a * h).sum(1)
        mf = m.unsqueeze(-1).float(); mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1); mx = h.masked_fill(~m.unsqueeze(-1), -1e4).max(1).values
        return self.head(torch.cat([att, mean, mx, torch.log1p(mf.sum(1)) / 5], -1)).squeeze(-1)


def run(tr, va, seed, epochs=25):
    torch.manual_seed(seed)
    mu = XS[tr][M[tr]].mean(0); sd = XS[tr][M[tr]].std(0) + 1e-6
    norm = lambda a: np.clip((a - mu) / sd, -6, 6).astype(np.float32)
    xt, mt = torch.tensor(norm(XS[tr])).to(dev), torch.tensor(M[tr]).to(dev); yt, wt = torch.tensor(y[tr]).to(dev), torch.tensor(w[tr]).to(dev)
    xv, mv = torch.tensor(norm(XS[va])).to(dev), torch.tensor(M[va]).to(dev)
    pw = float(((1 - y[tr]) * w[tr]).sum() / max(y[tr].sum(), 1)) ** 0.5
    net = MIL(nf).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tr), device=dev)
        for b in range(0, len(tr), 64):
            j = perm[b:b + 64]; opt.zero_grad()
            loss = (nn.functional.binary_cross_entropy_with_logits(net(xt[j], mt[j]), yt[j], reduction="none") * wt[j] * torch.where(yt[j] > 0, pw, 1.0)).mean()
            loss.backward(); opt.step()
        sched.step()
    net.eval()
    with torch.no_grad(): return torch.cat([torch.sigmoid(net(xv[b:b + 512], mv[b:b + 512])) for b in range(0, len(va), 512)]).cpu().numpy()


oof = np.zeros(n)
for k in range(5):
    tr = np.where(fold != k)[0]; va = np.where(fold == k)[0]
    oof[va] = np.mean([run(tr, va, sd) for sd in (SEED, 7)], axis=0); print(f"fold {k} done {time.time()-t:.0f}s", flush=True)
np.save(WORK / "mil_oof.npy", oof)
lab = (P.grp != "unlabeled").values; lgbm = P.oof_risk.values; rn = lambda v: pd.Series(v).rank(pct=True).values
def rep(name, s): print(f"{name:26s} AP(all sampled pairs) {average_precision_score(y, s):.4f}   AP(pos vs hard negatives) {average_precision_score(y[lab], s[lab]):.4f}", flush=True)
rep("LightGBM OOF (dev_oof)", lgbm); rep("attention-MIL OOF", oof)
for wt_ in (0.2, 0.35, 0.5): rep(f"rank blend w_MIL={wt_}", (1 - wt_) * rn(lgbm) + wt_ * rn(oof))
pos = y == 1; print("missed positives (LGBM OOF<0.1):", int((pos & (lgbm < 0.1)).sum()), " of which MIL ranks in its top 5%:", int((pos & (lgbm < 0.1) & (rn(oof) > 0.95)).sum()), " | corr(LGBM, MIL) on positives:", round(float(np.corrcoef(rn(lgbm)[pos], rn(oof)[pos])[0, 1]), 3))
