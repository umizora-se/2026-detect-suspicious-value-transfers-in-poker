"""GRU evidence model: planted evidence hands vs the other hands of positive pairs.

Trained on development positive pairs (45k pair-hands, 1,817 positives) with the
family as a conditioning input; GroupKFold OOF by pair -> MAP@5. Final models
(3 seeds) score every evaluation (pair, hand) with the predicted family ->
work/seq_evidence_eval.parquet (pid_a, pid_b, hand_id, s_ev).
"""
import os, sys, time
import numpy as np
import pandas as pd
import polars as pl
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from config import DATA, WORK, FAMILIES, SEED
from evidence import map5_from_scores

L = 33
FAM_ID = {f: i + 1 for i, f in enumerate(FAMILIES)}   # 0 = none/unknown


def main(epochs=int(os.environ.get("SEV_EPOCHS", "15")), hidden=int(os.environ.get("SEV_HIDDEN", "128")), batch=512,
         seeds=tuple(int(x) for x in os.environ.get("SEV_SEEDS", "42,7,2024").split(","))):
    dev = torch.device("cuda"); t = time.time()
    z = np.load(WORK / "seq_hands.npz")
    T = {k: torch.from_numpy(z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]).to(dev) for k in z.files}
    for k in ["A_seat", "A_act", "A_st", "A_pa", "A_len"]:
        T[k] = T[k].long()

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.e_role = nn.Embedding(3, 8); s.e_act = nn.Embedding(6, 12); s.e_st = nn.Embedding(4, 4); s.e_pa = nn.Embedding(8, 4); s.e_fam = nn.Embedding(4, 8)
            s.lin = nn.Linear(5, 12)
            s.gru = nn.GRU(40, hidden, batch_first=True, bidirectional=True, num_layers=2, dropout=0.1)
            s.static = nn.Linear(10 * 2 + 3 + 1 + 8, 48)
            s.head = nn.Sequential(nn.Linear(hidden * 4 + 48, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

        def forward(s, hidx, sa, sb, fam):
            seat = T["A_seat"][hidx]; L_ = T["A_len"][hidx]
            role = torch.where(seat == sa[:, None], 1, torch.where(seat == sb[:, None], 2, 0))
            x = torch.cat([s.e_role(role), s.e_act(T["A_act"][hidx]), s.e_st(T["A_st"][hidx]), s.e_pa(T["A_pa"][hidx]), s.lin(T["A_cont"][hidx])], -1)
            mask = (torch.arange(L, device=dev)[None, :] < L_[:, None]).float()
            h, _ = s.gru(x)
            mean = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
            mx = (h + (mask[:, :, None] - 1) * 1e4).max(1).values
            Sh = T["S"][hidx]; ar = torch.arange(len(hidx), device=dev)
            st = torch.cat([Sh[ar, sa], Sh[ar, sb], T["H"][hidx], (sa - sb).abs().float()[:, None] / 5, s.e_fam(fam)], -1)
            return s.head(torch.cat([mean, mx, F.relu(s.static(st))], -1)).squeeze(-1)

    # ---- data: positive pairs' hands
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    pos = lab[lab.label == 1]
    ev = pd.read_csv(DATA / "development_evidence.csv"); rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
    ids = pl.read_parquet(WORK / "seq_index_development_ids.parquet").to_pandas(); ids["row"] = np.arange(len(ids))
    idx = np.load(WORK / "seq_index_development.npz")
    m = ids.merge(pos[["pid_a", "pid_b", "pair_id", "behavior_family"]], on=["pid_a", "pid_b"], how="inner")
    rows = m.row.values
    y = np.array([h in rel[p] for p, h in zip(m.pair_id, m.hand_id)]).astype(np.float32)
    fam = m.behavior_family.map(FAM_ID).values.astype(np.int64); grp = m.pair_id.values
    # position within pair (evidence is early): add as pos_frac through H? use rank in time order: ids are time-sorted per pair
    print("positive pair-hands", len(y), "evidence", int(y.sum()), f"{time.time()-t:.0f}s", flush=True)
    Xh = torch.from_numpy(idx["hidx"][rows].astype(np.int64)).to(dev); Xa = torch.from_numpy(idx["sa"][rows].astype(np.int64)).to(dev)
    Xb = torch.from_numpy(idx["sb"][rows].astype(np.int64)).to(dev); Y = torch.from_numpy(y).to(dev); FM = torch.from_numpy(fam).to(dev)
    pos_w = float((len(y) - y.sum()) / y.sum()) ** 0.5

    def fit(tr_idx, seed):
        torch.manual_seed(seed); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        n = len(tr_idx); steps = epochs * ((n + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
        tr_t = torch.from_numpy(tr_idx).to(dev)
        for ep in range(epochs):
            net.train(); perm = tr_t[torch.randperm(n, device=dev)]
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                swap = torch.rand(len(b), device=dev) < 0.5
                sa_, sb_ = torch.where(swap, Xb[b], Xa[b]), torch.where(swap, Xa[b], Xb[b])
                out = net(Xh[b], sa_, sb_, FM[b])
                w = torch.where(Y[b] > 0, pos_w, 1.0)
                loss = (F.binary_cross_entropy_with_logits(out, Y[b], reduction="none") * w).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        return net

    @torch.no_grad()
    def predict(net, hidx, sa, sb, fm, bs=16384):
        net.eval(); out = np.zeros(len(hidx), np.float32)
        for i in range(0, len(hidx), bs):
            h = torch.from_numpy(hidx[i:i + bs].astype(np.int64)).to(dev); a = torch.from_numpy(sa[i:i + bs].astype(np.int64)).to(dev)
            b = torch.from_numpy(sb[i:i + bs].astype(np.int64)).to(dev); f = torch.from_numpy(fm[i:i + bs].astype(np.int64)).to(dev)
            out[i:i + bs] = ((net(h, a, b, f) + net(h, b, a, f)) / 2).cpu().numpy()
        return out

    oof = np.zeros(len(y), np.float32)
    for k, (a, b) in enumerate(GroupKFold(5).split(rows, y, grp)):
        preds = [predict(fit(a, SEED + 10 * k + j), idx["hidx"][rows[b]], idx["sa"][rows[b]], idx["sb"][rows[b]], fam[b]) for j in range(len(seeds))]
        oof[b] = np.mean(preds, axis=0)
        print(f"fold {k} done {time.time()-t:.0f}s", flush=True)
    m["started_at"] = np.arange(len(m)); m["y"] = y
    print(f"GRU evidence MAP@5={map5_from_scores(m, oof, rel):.4f}", flush=True)
    for f in FAMILIES:
        mk = (m.behavior_family == f).values
        print(f"   {f}: MAP@5={map5_from_scores(m[mk], oof[mk], rel):.4f}")
    m[["pair_id", "hand_id", "behavior_family", "y"]].assign(s_gru=oof).to_parquet(WORK / "seq_evidence_dev_oof.parquet")
    # ---- final models and evaluation scoring with the predicted family (from work/eval_scores.parquet)
    nets = [fit(np.arange(len(y)), s) for s in seeds]
    es = pd.read_parquet(WORK / "eval_scores.parquet")[["pid_a", "pid_b", "predicted_behavior"]]
    eids = pl.read_parquet(WORK / "seq_index_evaluation_ids.parquet").to_pandas(); eids["row"] = np.arange(len(eids))
    eidx = np.load(WORK / "seq_index_evaluation.npz")
    me = eids.merge(es, on=["pid_a", "pid_b"], how="inner")
    fe = me.predicted_behavior.map(FAM_ID).fillna(0).values.astype(np.int64); r = me.row.values
    sc = np.mean([predict(n_, eidx["hidx"][r], eidx["sa"][r], eidx["sb"][r], fe) for n_ in nets], axis=0)
    me[["pid_a", "pid_b", "hand_id"]].assign(s_gru=sc).to_parquet(WORK / "seq_evidence_eval.parquet")
    torch.save([n_.state_dict() for n_ in nets], WORK / "seq_evidence_nets.pt")
    print("eval scored", len(me), f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
