"""GPU sequence model for hand-level PU scoring (GRU over the action sequence).

Stage 1 (--build): encode every hand once as padded action arrays + per-seat
static features -> work/seq_hands.npz, and index every (pair, hand) of the
candidate pairs as (hand_idx, seat_a, seat_b) -> work/seq_index_{phase}.npz.
Stage 2 (--train): PU training on hands of labelled pairs (positives, confirmed
non-targets, sampled unlabelled), GroupKFold OOF by pair, plus a 4-way family
head; then score every (pair, hand) and aggregate per pair
-> work/handseq_{phase}.parquet (columns hseq_* / hseq_<fam>_*).
"""
import sys, os, time, glob
import numpy as np
import pandas as pd
import polars as pl
from config import DATA, WORK, FAMILIES, SEED

L = 33
ACT = {"fold": 0, "check": 1, "call": 2, "bet": 3, "raise": 4, "all_in": 5}
STREET = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
RANK = {r: i for i, r in enumerate("23456789TJQKA", 2)}


def chen(c1, c2):
    r1, r2 = RANK[c1[0]], RANK[c2[0]]; hi, lo = max(r1, r2), min(r1, r2)
    base = {14: 10, 13: 8, 12: 7, 11: 6}.get(hi, hi / 2)
    if r1 == r2:
        return max(5, base * 2)
    s = base + (2 if c1[1] == c2[1] else 0); gap = hi - lo - 1; s -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if gap <= 1 and hi < 12:
        s += 1
    return s


def build():
    t = time.time()
    hands = pl.read_parquet(DATA / "hands.parquet").select("hand_id", "big_blind", "board_cards", "final_pot", "phase").sort("hand_id").with_row_index("hidx")
    hands = hands.with_columns(board_n=pl.when(pl.col("board_cards").fill_null("") == "").then(0).otherwise(pl.col("board_cards").fill_null("").str.split(" ").list.len()).cast(pl.Int8))
    players = pl.read_parquet(WORK / "players_map.parquet")
    seats = pl.read_parquet(DATA / "seats.parquet").join(players, on="player_id").join(hands.select("hand_id", "hidx", "big_blind"), on="hand_id")
    strength = pl.read_parquet(WORK / "seat_strength.parquet").select("hand_id", "pid", "hr", "is_best")
    seats = seats.join(strength, on=["hand_id", "pid"], how="left")
    ch = np.array([chen(a, b) for a, b in zip(seats["hole_card_1"].to_list(), seats["hole_card_2"].to_list())], dtype=np.float32)
    seats = seats.with_columns(chen=pl.Series(ch))
    N = hands.height
    # per-seat static [N, 6, 10]
    S = np.zeros((N, 6, 10), dtype=np.float16)
    hi = seats["hidx"].to_numpy(); sn = seats["seat_no"].to_numpy(); bb = seats["big_blind"].to_numpy().astype(np.float32)
    S[hi, sn, 0] = seats["chen"].to_numpy() / 10
    S[hi, sn, 1] = np.where(seats["hr"].is_null().to_numpy(), 1.1, seats["hr"].fill_null(0).to_numpy() / 7462)
    S[hi, sn, 2] = np.log1p(seats["total_contribution"].to_numpy() / bb) / 5
    S[hi, sn, 3] = np.clip(seats["net_chips"].to_numpy() / bb / 50, -3, 3)
    S[hi, sn, 4] = np.log1p(seats["starting_stack"].to_numpy() / bb) / 6
    S[hi, sn, 5] = seats["folded"].to_numpy(); S[hi, sn, 6] = seats["went_to_showdown"].to_numpy()
    S[hi, sn, 7] = (seats["won_share"].to_numpy() > 0); S[hi, sn, 8] = seats["total_contribution"].to_numpy() > 0
    S[hi, sn, 9] = seats["is_best"].fill_null(0).to_numpy()
    # seat lookup per (hidx, pid) for pair indexing
    seat_of = seats.select("hand_id", "pid", "seat_no")
    print("seats done", f"{time.time()-t:.0f}s", flush=True)
    # actions [N, L]
    act = pl.read_parquet(DATA / "actions.parquet").join(players, on="player_id").join(hands.select("hand_id", "hidx", "big_blind"), on="hand_id")
    act = act.join(seat_of, on=["hand_id", "pid"]).sort("hidx", "action_no")
    ai = act["hidx"].to_numpy(); an = act["action_no"].to_numpy().astype(np.int64)
    assert an.max() < L
    A_seat = np.full((N, L), 6, dtype=np.int8); A_act = np.zeros((N, L), np.int8); A_st = np.zeros((N, L), np.int8); A_pa = np.zeros((N, L), np.int8)
    A_cont = np.zeros((N, L, 5), np.float16); A_len = np.zeros(N, np.int8)
    bb = act["big_blind"].to_numpy().astype(np.float32)
    A_seat[ai, an] = act["seat_no"].to_numpy()
    A_act[ai, an] = act["action"].replace_strict(ACT, return_dtype=pl.Int8).to_numpy()
    A_st[ai, an] = act["street"].replace_strict(STREET, return_dtype=pl.Int8).to_numpy()
    A_pa[ai, an] = act["players_active"].to_numpy()
    amt = act["amount"].to_numpy() / bb; pot = act["pot_before"].to_numpy() / bb; tc = act["to_call"].to_numpy() / bb; stk = act["stack_before"].to_numpy() / bb
    A_cont[ai, an, 0] = np.log1p(amt) / 5; A_cont[ai, an, 1] = np.log1p(pot) / 6; A_cont[ai, an, 2] = np.log1p(tc) / 5
    A_cont[ai, an, 3] = np.log1p(stk) / 6; A_cont[ai, an, 4] = np.clip(amt / np.maximum(pot, 1), 0, 5) / 5
    np.maximum.at(A_len, ai, (an + 1).astype(np.int8))
    H = np.zeros((N, 3), np.float16)
    H[:, 0] = hands["big_blind"].to_numpy() / 10; H[:, 1] = hands["board_n"].to_numpy() / 5; H[:, 2] = np.log1p(hands["final_pot"].to_numpy() / hands["big_blind"].to_numpy()) / 7
    np.savez(WORK / "seq_hands.npz", S=S, A_seat=A_seat, A_act=A_act, A_st=A_st, A_pa=A_pa, A_cont=A_cont, A_len=A_len, H=H)
    print("hand tensors done", N, f"{time.time()-t:.0f}s", flush=True)
    # pair-hand index per phase
    for phase in ["development", "evaluation"]:
        lf = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == phase).select("pid_a", "pid_b", "hand_id", "started_at")
        lf = lf.join(hands.select("hand_id", "hidx").lazy(), on="hand_id")
        lf = lf.join(seat_of.lazy().rename({"pid": "pid_a", "seat_no": "sa"}), on=["hand_id", "pid_a"]).join(seat_of.lazy().rename({"pid": "pid_b", "seat_no": "sb"}), on=["hand_id", "pid_b"])
        df = lf.sort("pid_a", "pid_b", "started_at").select("pid_a", "pid_b", "hand_id", "hidx", "sa", "sb").collect()
        np.savez(WORK / f"seq_index_{phase}.npz", pid_a=df["pid_a"].to_numpy().astype(np.int32), pid_b=df["pid_b"].to_numpy().astype(np.int32),
                 hidx=df["hidx"].to_numpy().astype(np.int32), sa=df["sa"].to_numpy().astype(np.int8), sb=df["sb"].to_numpy().astype(np.int8))
        df.select("pid_a", "pid_b", "hand_id").write_parquet(WORK / f"seq_index_{phase}_ids.parquet")
        print(phase, "index", df.height, f"{time.time()-t:.0f}s", flush=True)


def aggregate_seq(df: pl.DataFrame) -> pl.DataFrame:
    out = None
    for col in ["s_seq", "s_seq_coor", "s_seq_dire", "s_seq_soft"]:
        c = pl.col(col); pre = "hseq" if col == "s_seq" else "hseq_" + col[6:]
        agg = df.group_by("pid_a", "pid_b").agg([c.max().alias(f"{pre}_max"), c.top_k(3).mean().alias(f"{pre}_top3"), c.top_k(5).mean().alias(f"{pre}_top5"),
                                                c.top_k(10).mean().alias(f"{pre}_top10"), c.mean().alias(f"{pre}_mean"), c.std().alias(f"{pre}_std"),
                                                (c > 0.5).mean().alias(f"{pre}_r50"), (c > 0.8).sum().alias(f"{pre}_n80"), c.quantile(0.9).alias(f"{pre}_q90")])
        out = agg if out is None else out.join(agg, on=["pid_a", "pid_b"])
    return out


def aggregate_subs(configs=((0.66, 1), (0.5, 2), (0.8, 3))):
    """Subsampled-set aggregates from the saved per-hand development scores (same hash filter as features.subsample)."""
    df = pl.read_parquet(WORK / "handseq_dev_hands.parquet")
    for frac, seed in configs:
        h = pl.col("hand_id").hash(seed=seed) % 10_000
        aggregate_seq(df.filter(h < int(frac * 10_000))).write_parquet(WORK / f"handseq_development_sub{seed}.parquet")
        print("sub", seed, "done", flush=True)


# ----------------------------------------------------------------------------- model
def load_tensors(dev):
    import torch
    z = np.load(WORK / "seq_hands.npz")
    T = {k: torch.from_numpy(z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]).to(dev) for k in z.files}
    T["A_seat"] = T["A_seat"].long(); T["A_act"] = T["A_act"].long(); T["A_st"] = T["A_st"].long(); T["A_pa"] = T["A_pa"].long(); T["A_len"] = T["A_len"].long()
    return T


def score_eval(hidden=int(os.environ.get("SEQ_HIDDEN", "128"))):
    """Per-hand scores of every evaluation (pair, hand) with the saved nets -> work/handseq_eval_hands.parquet"""
    import torch, torch.nn as nn, torch.nn.functional as F
    dev = torch.device("cuda"); t = time.time()
    T = load_tensors(dev)
    Net = make_net(T, dev, hidden)
    nets = []
    for sd in torch.load(WORK / "seq_nets.pt"):
        n_ = Net().to(dev); n_.load_state_dict(sd); n_.eval(); nets.append(n_)
    ix = np.load(WORK / "seq_index_evaluation.npz")
    out = np.zeros((len(ix["hidx"]), 4), np.float32)
    with torch.no_grad():
        for i in range(0, len(out), 16384):
            h = torch.from_numpy(ix["hidx"][i:i + 16384].astype(np.int64)).to(dev); a = torch.from_numpy(ix["sa"][i:i + 16384].astype(np.int64)).to(dev); b = torch.from_numpy(ix["sb"][i:i + 16384].astype(np.int64)).to(dev)
            o = torch.stack([(n_(h, a, b) + n_(h, b, a)) / 2 for n_ in nets]).mean(0)
            out[i:i + 16384, 0] = torch.sigmoid(o[:, 0]).cpu().numpy(); out[i:i + 16384, 1:] = torch.softmax(o[:, 1:], -1)[:, 1:].cpu().numpy()
    ids = pl.read_parquet(WORK / "seq_index_evaluation_ids.parquet")
    ids.with_columns(s_seq=pl.Series(out[:, 0]), s_seq_coor=pl.Series(out[:, 1]), s_seq_dire=pl.Series(out[:, 2]), s_seq_soft=pl.Series(out[:, 3])).write_parquet(WORK / "handseq_eval_hands.parquet")
    print("eval hands scored", len(out), f"{time.time()-t:.0f}s")


def make_net(T, dev, hidden):
    import torch, torch.nn as nn, torch.nn.functional as F

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.e_role = nn.Embedding(3, 8); s.e_act = nn.Embedding(6, 12); s.e_st = nn.Embedding(4, 4); s.e_pa = nn.Embedding(8, 4)
            s.lin = nn.Linear(5, 12)
            s.gru = nn.GRU(40, hidden, batch_first=True, bidirectional=True)
            s.static = nn.Linear(10 * 2 + 3 + 1, 32)
            s.head = nn.Sequential(nn.Linear(hidden * 4 + 32, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 5))

        def forward(s, hidx, sa, sb):
            seat = T["A_seat"][hidx]; L_ = T["A_len"][hidx]
            role = torch.where(seat == sa[:, None], 1, torch.where(seat == sb[:, None], 2, 0))
            x = torch.cat([s.e_role(role), s.e_act(T["A_act"][hidx]), s.e_st(T["A_st"][hidx]), s.e_pa(T["A_pa"][hidx]), s.lin(T["A_cont"][hidx])], -1)
            mask = (torch.arange(L, device=dev)[None, :] < L_[:, None]).float()
            h, _ = s.gru(x)
            mean = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
            mx = (h + (mask[:, :, None] - 1) * 1e4).max(1).values
            Sh = T["S"][hidx]; st = torch.cat([Sh[torch.arange(len(hidx)), sa], Sh[torch.arange(len(hidx)), sb], T["H"][hidx], (sa - sb).abs().float()[:, None] / 5], -1)
            return s.head(torch.cat([mean, mx, F.relu(s.static(st))], -1))
    return Net


def train_and_score(epochs=4, batch=2048, hidden=96, n_unl=4000, ev_weight=3.0, seeds=(42,)):
    import torch, torch.nn as nn, torch.nn.functional as F
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    dev = torch.device("cuda")
    t = time.time()
    T = load_tensors(dev)
    print("tensors on gpu", f"{time.time()-t:.0f}s", flush=True)
    Net = make_net(T, dev, hidden)

    # ---- training data: hands of labelled + sampled unlabelled pairs
    idx = np.load(WORK / "seq_index_development.npz")
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    ev = pd.read_csv(DATA / "development_evidence.csv"); ev_keys = set(zip(ev.pair_id, ev.hand_id))
    ids = pl.read_parquet(WORK / "seq_index_development_ids.parquet").to_pandas()
    pairs = ids[["pid_a", "pid_b"]].drop_duplicates().merge(lab[["pid_a", "pid_b", "pair_id", "label", "behavior_family"]], on=["pid_a", "pid_b"], how="left")
    rng = np.random.RandomState(SEED)
    unl = pairs[pairs.label.isna()].sample(n_unl, random_state=rng).assign(label=0.0, behavior_family="none")
    trp = pd.concat([pairs[pairs.label.notna()], unl]); trp["grp"] = np.arange(len(trp))
    m = ids.merge(trp, on=["pid_a", "pid_b"], how="inner")
    rows = m.index.values  # ids has default RangeIndex aligned with idx arrays
    # m keeps left order? merge resets index; recover row positions via a key
    ids["row"] = np.arange(len(ids)); m = ids.merge(trp, on=["pid_a", "pid_b"], how="inner"); rows = m.row.values
    y = m.label.values.astype(np.float32); grp = m.grp.values
    fam = m.behavior_family.map({"none": 0, **{f: i + 1 for i, f in enumerate(FAMILIES)}}).values.astype(np.int64)
    is_ev = np.array([(p, h) in ev_keys for p, h in zip(m.pair_id.fillna(""), m.hand_id)])
    w = np.where(y == 1, np.where(is_ev, ev_weight, 1.0), 1.0).astype(np.float32)
    w = np.where(y == 1, w * (w[y == 0].sum() / w[y == 1].sum()) ** 0.5, w)
    print("train pair-hands", len(y), "pos", int(y.sum()), f"{time.time()-t:.0f}s", flush=True)
    Xh = torch.from_numpy(idx["hidx"][rows].astype(np.int64)).to(dev); Xa = torch.from_numpy(idx["sa"][rows].astype(np.int64)).to(dev); Xb = torch.from_numpy(idx["sb"][rows].astype(np.int64)).to(dev)
    Y = torch.from_numpy(y).to(dev); W = torch.from_numpy(w).to(dev); FAM = torch.from_numpy(fam).to(dev)

    def fit(tr_idx, seed):
        torch.manual_seed(seed); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        n = len(tr_idx); steps = epochs * ((n + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
        tr_t = torch.from_numpy(tr_idx).to(dev)
        for ep in range(epochs):
            net.train(); perm = tr_t[torch.randperm(n, device=dev)]
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                swap = torch.rand(len(b), device=dev) < 0.5   # symmetrise A/B
                sa_, sb_ = torch.where(swap, Xb[b], Xa[b]), torch.where(swap, Xa[b], Xb[b])
                out = net(Xh[b], sa_, sb_)
                loss = (F.binary_cross_entropy_with_logits(out[:, 0], Y[b], reduction="none") * W[b]).mean()
                loss = loss + 0.5 * (F.cross_entropy(out[:, 1:], FAM[b], reduction="none") * W[b]).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        return net

    @torch.no_grad()
    def predict(net, hidx, sa, sb, bs=16384):
        net.eval(); out = np.zeros((len(hidx), 4), np.float32)
        for i in range(0, len(hidx), bs):
            h = torch.from_numpy(hidx[i:i + bs].astype(np.int64)).to(dev); a = torch.from_numpy(sa[i:i + bs].astype(np.int64)).to(dev); b = torch.from_numpy(sb[i:i + bs].astype(np.int64)).to(dev)
            o = (net(h, a, b) + net(h, b, a)) / 2
            out[i:i + bs, 0] = torch.sigmoid(o[:, 0]).cpu().numpy(); out[i:i + bs, 1:] = torch.softmax(o[:, 1:], -1)[:, 1:].cpu().numpy()
        return out

    oof = np.zeros((len(y), 4), np.float32)
    for k, (a, b) in enumerate(GroupKFold(5).split(rows, y, grp)):
        net = fit(a, SEED + k); oof[b] = predict(net, idx["hidx"][rows[b]], idx["sa"][rows[b]], idx["sb"][rows[b]])
        print(f"fold {k} AUC={roc_auc_score(y[b], oof[b, 0]):.4f} {time.time()-t:.0f}s", flush=True)
    print(f"seq PU OOF AUC={roc_auc_score(y, oof[:, 0]):.4f}; evidence={oof[is_ev, 0].mean():.3f} other-pos={oof[(y==1)&~is_ev, 0].mean():.3f} neg={oof[y==0, 0].mean():.3f}", flush=True)
    nets = [fit(np.arange(len(y)), s) for s in seeds]
    pd.DataFrame({"pair_id": m.pair_id.values, "hand_id": m.hand_id.values, "s_seq": oof[:, 0], "s_seq_coor": oof[:, 1], "s_seq_dire": oof[:, 2], "s_seq_soft": oof[:, 3]}).to_parquet(WORK / "handseq_train_oof.parquet")
    # ---- score everything and aggregate
    for phase in ["development", "evaluation"]:
        ix = np.load(WORK / f"seq_index_{phase}.npz")
        sc = np.mean([predict(n_, ix["hidx"], ix["sa"], ix["sb"]) for n_ in nets], axis=0)
        if phase == "development":
            sc[rows] = oof
        df = pl.DataFrame({"pid_a": ix["pid_a"], "pid_b": ix["pid_b"], "s_seq": sc[:, 0], "s_seq_coor": sc[:, 1], "s_seq_dire": sc[:, 2], "s_seq_soft": sc[:, 3]})
        if phase == "development":
            hid = pl.read_parquet(WORK / "seq_index_development_ids.parquet").select("hand_id")
            df.with_columns(hand_id=hid["hand_id"]).write_parquet(WORK / "handseq_dev_hands.parquet")
        out = aggregate_seq(df)
        out.write_parquet(WORK / f"handseq_{phase}.parquet")
        print(phase, "aggregated", out.shape, f"{time.time()-t:.0f}s", flush=True)
    torch.save([n_.state_dict() for n_ in nets], WORK / "seq_nets.pt")


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    if "--train" in sys.argv:
        seeds = tuple(int(x) for x in os.environ.get("SEQ_SEEDS", "42,7,2024").split(","))
        train_and_score(epochs=int(os.environ.get("SEQ_EPOCHS", "4")), hidden=int(os.environ.get("SEQ_HIDDEN", "128")), seeds=seeds)
        aggregate_subs()
    if "--subs" in sys.argv:
        aggregate_subs()
    if "--score-eval" in sys.argv:
        score_eval()
