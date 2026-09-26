"""SetRank-style stage 2: self-attention over the 12 shortlisted hands of a pair (permutation-equivariant), listwise loss.
Inputs per hand: standardised ranker features + stage-1 score rank + consensus features; family embedding. GPU."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupKFold
from config import WORK, SEED, FAMILIES
from ranker_ablate import load
from evidence import map5_from_scores, consensus, STAGE2_K
import stage2_experiment as S
from stage2_experiment import stage2
torch.manual_seed(SEED); np.random.seed(SEED); dev = torch.device("cuda")
ph, rel, F, RELF = load(); S.ph = ph; S.consensus = consensus
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy"); _, two = stage2(s1, K=12, trunc=10)
g = ph.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values; ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
cur = 0.5 * rn(two) + 0.5 * rn(et); print("current blend:", ev(cur), " two-stage LGBM:", ev(two), flush=True)
d = ph.copy(); d["s1"] = s1; d["rk1"] = d.groupby("pair_id").s1.rank(ascending=False, method="first"); sl = d[d.rk1 <= STAGE2_K].copy()
C, CF = consensus(sl); sl = pd.concat([sl, C], axis=1); feats = list(F) + CF + ["s1"]
sl["s1r"] = sl.groupby("pair_id").s1.rank(pct=True); feats.append("s1r")
X = sl[feats].values.astype(np.float32); X = np.nan_to_num((X - X.mean(0)) / (X.std(0) + 1e-6)).clip(-6, 6)
pairs = sl.pair_id.unique(); pidx = {p: i for i, p in enumerate(pairs)}; L = STAGE2_K
Xs = np.zeros((len(pairs), L, X.shape[1]), np.float32); Ys = np.zeros((len(pairs), L), np.float32); M = np.zeros((len(pairs), L), bool); fam = np.zeros(len(pairs), np.int64)
pos_in = np.zeros(len(sl), np.int64); slot = np.zeros(len(sl), np.int64)
for i, (p, grp) in enumerate(sl.groupby("pair_id", sort=False)):
    idx = sl.index.get_indexer(grp.index); n = len(idx); Xs[pidx[p], :n] = X[idx]; Ys[pidx[p], :n] = grp.y.values; M[pidx[p], :n] = True
    fam[pidx[p]] = FAMILIES.index(grp.behavior_family.iloc[0]); pos_in[idx] = pidx[p]; slot[idx] = np.arange(n)


class SetRank(nn.Module):
    def __init__(self, nf, dm=64):
        super().__init__(); self.inp = nn.Sequential(nn.Linear(nf, dm), nn.ReLU(), nn.Dropout(0.2)); self.fam = nn.Embedding(3, dm)
        enc = nn.TransformerEncoderLayer(dm, 4, dm * 2, dropout=0.2, batch_first=True); self.tf = nn.TransformerEncoder(enc, 2)
        self.out = nn.Sequential(nn.Linear(2 * dm, dm), nn.ReLU(), nn.Dropout(0.2), nn.Linear(dm, 1))
    def forward(self, x, m, f):
        h = self.inp(x) + self.fam(f)[:, None, :]; h2 = self.tf(h, src_key_padding_mask=~m)
        return self.out(torch.cat([h, h2], -1)).squeeze(-1).masked_fill(~m, -1e4)


def listwise_loss(logits, y, m):     # softmax cross-entropy over the set with multiple relevant items (ListNet-style)
    logp = torch.log_softmax(logits, -1); w = y * m.float(); return -(w * logp).sum(-1).div(w.sum(-1).clamp(min=1)).mean()


def run(tr, va, seed, epochs=60):
    torch.manual_seed(seed); net = SetRank(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    xt, yt, mt, ft = [torch.tensor(a[tr]).to(dev) for a in (Xs, Ys, M, fam)]; xv, mv, fv = [torch.tensor(a[va]).to(dev) for a in (Xs, M, fam)]
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(tr), device=dev)
        for b in range(0, len(tr), 32):
            j = perm[b:b + 32]; opt.zero_grad(); loss = listwise_loss(net(xt[j], mt[j], ft[j]), yt[j], mt[j]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(xv, mv, fv).cpu().numpy()


oof = np.zeros((len(pairs), L)); gk = GroupKFold(5)
for tr, va in gk.split(Xs, Ys, pairs):
    p = np.zeros((len(va), L))
    for sd in (SEED, 7, 2024): p += run(tr, va, sd)
    oof[va] = p / 3
sr = np.full(len(ph), np.nan); sr_sl = oof[pos_in, slot]
m = d[["pair_id", "hand_id"]].merge(sl[["pair_id", "hand_id"]].assign(sr=sr_sl), on=["pair_id", "hand_id"], how="left")
setr = np.where(m.sr.notna(), m.sr.fillna(0), -1e9 + s1)
print("SetRank stage-2 alone:", ev(setr), " | blend et .5:", ev(0.5 * rn(setr) + 0.5 * rn(et)), " | avg(LGBM two, SetRank) then et:", ev(0.5 * (0.5 * rn(two) + 0.5 * rn(setr)) + 0.5 * rn(et)), flush=True)
np.save(WORK / "setrank_oof.npy", setr)
