"""Transformer over the action sequence of a (pair, hand): planted-evidence classifier, GroupKFold by pair, OOF scores
for the evidence blend. GPU. Optionally concatenates the hand-level tabular features (TAB=1)."""
import os, time, numpy as np, pandas as pd, polars as pl, torch, torch.nn as nn
from sklearn.model_selection import GroupKFold
from config import WORK, SEED, FAMILIES
torch.manual_seed(SEED); np.random.seed(SEED)
dev = torch.device("cuda"); TAB = os.environ.get("TAB", "1") == "1"; EPOCHS = int(os.environ.get("EPOCHS", "12")); L = 48
seq = pl.read_parquet(WORK / "seq_tokens.parquet").to_pandas()
from ranker_ablate import load
ph, rel, F, RELF = load()
from evidence import map5_from_scores
import stage2_experiment as S
from stage2_experiment import stage2
from evidence import consensus
S.ph = ph; S.consensus = consensus
d = ph[["pair_id", "hand_id", "behavior_family"]].merge(seq, on=["pair_id", "hand_id"], how="left")
assert d.y.notna().all(), "sequence missing for some pair-hands"
N = len(d); print("sequences", N, "evidence", int(d.y.sum()), "TAB", TAB, flush=True)
CAT = ["role", "act_i", "street_i"]; NUM = ["amt_pot", "call_pot", "pot_bb", "hr_pct", "surprise", "exp_aggr", "exp_fold", "players_active"]
Xc = np.zeros((N, L, 3), np.int64); Xn = np.zeros((N, L, len(NUM)), np.float32); mask = np.zeros((N, L), bool)
for i, r in enumerate(d.itertuples()):
    n = min(len(r.role), L)
    for j, c in enumerate(CAT): Xc[i, :n, j] = np.asarray(getattr(r, c))[:n]
    for j, c in enumerate(NUM): Xn[i, :n, j] = np.asarray(getattr(r, c))[:n]
    mask[i, :n] = True
Xn[:, :, 2] = np.log1p(Xn[:, :, 2]); Xn = (Xn - Xn[mask].mean(0)) / (Xn[mask].std(0) + 1e-6)
Xt = None
if TAB:
    Xt = ph[F].values.astype(np.float32); Xt = np.nan_to_num((Xt - Xt.mean(0)) / (Xt.std(0) + 1e-6)).clip(-6, 6)
y = d.y.values.astype(np.float32); grp = ph.pair_id.values; fam = ph.behavior_family.values


class Net(nn.Module):
    def __init__(self, dm=64, nt=0):
        super().__init__()
        self.er, self.ea, self.es = nn.Embedding(3, 16), nn.Embedding(6, 16), nn.Embedding(4, 8)
        self.pos = nn.Embedding(L, dm); self.inp = nn.Linear(16 + 16 + 8 + len(NUM), dm)
        enc = nn.TransformerEncoderLayer(dm, 4, dm * 2, dropout=0.2, batch_first=True); self.tf = nn.TransformerEncoder(enc, 2)
        self.tab = nn.Sequential(nn.Linear(nt, 64), nn.ReLU(), nn.Dropout(0.3)) if nt else None
        self.head = nn.Sequential(nn.Linear(2 * dm + (64 if nt else 0), 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, xc, xn, m, xt=None):
        h = torch.cat([self.er(xc[..., 0]), self.ea(xc[..., 1]), self.es(xc[..., 2]), xn], -1)
        h = self.inp(h) + self.pos(torch.arange(L, device=h.device))[None]
        h = self.tf(h, src_key_padding_mask=~m)
        mf = m.unsqueeze(-1).float(); mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1); mx = (h.masked_fill(~m.unsqueeze(-1), -1e4)).max(1).values
        z = torch.cat([mean, mx] + ([self.tab(xt)] if self.tab is not None else []), -1)
        return self.head(z).squeeze(-1)


def run_fold(tr, va, seed):
    torch.manual_seed(seed)
    net = Net(nt=Xt.shape[1] if TAB else 0).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pw = torch.tensor((len(tr) - y[tr].sum()) / y[tr].sum(), device=dev) ** 0.5
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    tc, tn, tm, ty = [torch.tensor(a[tr]).to(dev) for a in (Xc, Xn, mask, y)]; tt = torch.tensor(Xt[tr]).to(dev) if TAB else None
    vc, vn, vm = [torch.tensor(a[va]).to(dev) for a in (Xc, Xn, mask)]; vt = torch.tensor(Xt[va]).to(dev) if TAB else None
    bs = 256; idx = np.arange(len(tr))
    for ep in range(EPOCHS):
        net.train(); np.random.shuffle(idx)
        for b in range(0, len(idx), bs):
            j = torch.tensor(idx[b:b + bs], device=dev)
            opt.zero_grad(); loss = lossf(net(tc[j], tn[j], tm[j], tt[j] if TAB else None), ty[j]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(vc[b:b + 2048], vn[b:b + 2048], vm[b:b + 2048], vt[b:b + 2048] if TAB else None) for b in range(0, len(va), 2048)]).cpu().numpy()


t = time.time(); oof = np.zeros(N)
for f in FAMILIES:
    idx = np.where(fam == f)[0]
    for k, (tr, va) in enumerate(GroupKFold(5).split(idx, y[idx], grp[idx])):
        p = np.zeros(len(va))
        for sd in (SEED, 7):
            p += run_fold(idx[tr], idx[va], sd)
        oof[idx[va]] = p / 2
    print(f"family {f} done {time.time()-t:.0f}s", flush=True)
ev = lambda s: round(map5_from_scores(ph, s, rel), 4)
g = grp; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
print("transformer alone MAP@5:", ev(oof), flush=True)
pd.DataFrame({"pair_id": grp, "hand_id": ph.hand_id.values, "s_tf": oof}).to_parquet(WORK / f"seq_tf_dev_oof{'_tab' if TAB else ''}.parquet")
s1 = np.load(WORK / "s1_base_nodir.npy"); et = np.load(WORK / "s1_et_nodir.npy"); _, two = stage2(s1, K=12, trunc=10)
cur = 0.5 * rn(two) + 0.5 * rn(et); print("current blend:", ev(cur))
for w in (0.1, 0.2, 0.3, 0.4):
    print(f"  blend w_tf={w}: {ev((1 - w) * cur + w * rn(oof))}", flush=True)
