"""Partner-informed policy: does a player's action depend on another player's HIDDEN cards?

policy.py models P0(action | situation, own cards). Here, for every action of player i and
every other player j seated in the hand, a second model P1 additionally sees j's cards
(preflop Chen, hand rank on the current board, whether j beats i) and j's public state
(still alive, seat distance, last aggressor). Both models are fitted on the same sampled
rows with the same parameters, so the per-action log-likelihood ratio

    llr(i, j, action) = log P1(a | ..., j) - log P0(a | ...)

is ~0 for an honest i (its action cannot depend on cards it cannot see beyond what the
public situation already explains) and positive when i plays as if it knew j's holding.
A pair's llr in both directions, compared with each player's llr against everyone else at
the table, is the direct test for coordination.

  --build : fit P0/P1, score every (action, j) row -> work/pip_actions.parquet
  --agg   : per (hand, pair) sums and per-pair features -> work/pip_{phase}{suffix}.parquet
"""
import sys, os, time, glob
import numpy as np
import pandas as pd
import polars as pl
from config import DATA, WORK, N_JOBS, SEED, MIN_SHARED
from policy import action_table, FEATS, STREETS, chen_col
from features import subsample, FRAC, SUFFIX

J_PUB = ["j_alive", "j_seat_dist", "j_last_aggr", "j_raises_before"]      # public: both models see these
J_HID = ["j_chen", "j_hr_pct", "j_beats", "j_rank_diff"]                     # j's hidden cards: only P1 sees these
J_FEATS = J_PUB + J_HID
# the baseline may see its own cards and public information only: the rank-among-players features
# of policy.py encode the other players' hidden cards and would leak j's strength into P0
OWN = [f for f in FEATS if f not in ("rank_pos", "is_best", "rank_live", "is_best_live", "beat_frac")]
NB = 10   # hash buckets for streaming


def build():
    import lightgbm as lgb
    from sklearn.metrics import log_loss
    t = time.time()
    act = action_table()
    players = pl.read_parquet(WORK / "players_map.parquet")
    seats = (pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id", "seat_no", "hole_card_1", "hole_card_2"])
             .join(players, on="player_id").drop("player_id")
             .with_columns(chen=chen_col("hole_card_1", "hole_card_2").cast(pl.Float32)).drop("hole_card_1", "hole_card_2"))
    st = pl.read_parquet(WORK / "street_strength.parquet").select("hand_id", "pid", "street_n", "hr")
    raw = pl.read_parquet(DATA / "actions.parquet", columns=["hand_id", "action_no", "player_id", "action", "amount", "to_call"]).join(players, on="player_id")
    folds = raw.filter(pl.col("action") == "fold").group_by("hand_id", "pid").agg(fold_no=pl.col("action_no").min())
    ag = raw.filter(pl.col("action").is_in(["bet", "raise"]) | ((pl.col("action") == "all_in") & (pl.col("amount") > pl.col("to_call")))) \
            .select("hand_id", "action_no", "pid").rename({"action_no": "ag_no", "pid": "pid_j"})
    # own hr on the current street, for j_beats
    act = act.join(st.rename({"hr": "hr_i"}), on=["hand_id", "pid", "street_n"], how="left")
    act = act.join(seats.select("hand_id", "pid", "seat_no"), on=["hand_id", "pid"], how="left")
    act = act.with_columns(hb=(pl.col("hand_id").hash(seed=1) % NB).cast(pl.Int8))
    print("action table", act.height, f"{time.time()-t:.0f}s", flush=True)

    def expand(a: pl.DataFrame) -> pl.DataFrame:
        r = a.join(seats.rename({"pid": "pid_j", "chen": "j_chen", "seat_no": "seat_j"}), on="hand_id").filter(pl.col("pid_j") != pl.col("pid"))
        r = r.join(st.rename({"pid": "pid_j", "hr": "hr_j"}), on=["hand_id", "pid_j", "street_n"], how="left")
        r = r.join(folds.rename({"pid": "pid_j", "fold_no": "j_fold_no"}), on=["hand_id", "pid_j"], how="left")
        # j's raises before this action: join j's raise action numbers, count those earlier
        jr = (r.select("hand_id", "action_no", "pid", "pid_j").join(ag, on=["hand_id", "pid_j"], how="inner")
                .filter(pl.col("ag_no") < pl.col("action_no"))
                .group_by("hand_id", "action_no", "pid", "pid_j").agg(j_raises_before=pl.len().cast(pl.Int8), j_last_no=pl.col("ag_no").max()))
        r = r.join(jr, on=["hand_id", "action_no", "pid", "pid_j"], how="left")
        # most recent raise in the hand before this action (by anyone)
        last = (r.select("hand_id", "action_no").unique().join(ag.select("hand_id", "ag_no"), on="hand_id", how="inner")
                  .filter(pl.col("ag_no") < pl.col("action_no")).group_by("hand_id", "action_no").agg(last_no=pl.col("ag_no").max()))
        r = r.join(last, on=["hand_id", "action_no"], how="left")
        return r.with_columns(
            j_hr_pct=pl.when(pl.col("hr_j").is_null()).then(-1.0).otherwise(pl.col("hr_j") / 7462).cast(pl.Float32),
            j_beats=pl.when(pl.col("hr_j").is_null() | pl.col("hr_i").is_null()).then(-1).otherwise((pl.col("hr_j") < pl.col("hr_i")).cast(pl.Int8)).cast(pl.Int8),
            j_rank_diff=pl.when(pl.col("hr_j").is_null() | pl.col("hr_i").is_null()).then(0.0).otherwise((pl.col("hr_i") - pl.col("hr_j")) / 7462).cast(pl.Float32),
            j_alive=(pl.col("j_fold_no").is_null() | (pl.col("j_fold_no") > pl.col("action_no"))).cast(pl.Int8),
            j_seat_dist=((pl.col("seat_j") - pl.col("seat_no")) % 6).cast(pl.Int8),
            j_raises_before=pl.col("j_raises_before").fill_null(0),
            j_last_aggr=(pl.col("j_last_no").is_not_null() & (pl.col("j_last_no") == pl.col("last_no"))).cast(pl.Int8),
        ).select(["hand_id", "action_no", "pid", "pid_j", "phase", "y", "street_n"] + [f for f in FEATS if f != "street_n"] + J_FEATS)

    # ---- training sample: rows from hands not involving a labelled positive pair
    pm = players.to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv"); pos = lab[lab.label == 1]
    pids = set(pos.player_1.map(pm)) | set(pos.player_2.map(pm))
    bad = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(
        pl.col("pid_a").is_in(list(pids)) & pl.col("pid_b").is_in(list(pids))).select("hand_id").unique().collect()
    rng = np.random.RandomState(SEED)
    tr_parts = []
    for b in range(NB):
        a = act.filter(pl.col("hb") == b).join(bad.with_columns(bad=pl.lit(1, pl.Int8)), on="hand_id", how="left").filter(pl.col("bad").is_null()).drop("bad")
        a = a[rng.choice(a.height, size=min(120_000, a.height), replace=False)]     # ~1.2M actions -> ~6M (i, j) rows
        tr_parts.append(expand(a))
    tr = pl.concat(tr_parts); del tr_parts
    print("training rows", tr.height, f"{time.time()-t:.0f}s", flush=True)
    F0 = OWN + J_PUB; F1 = F0 + J_HID
    X1 = tr.select(F1).to_numpy().astype(np.float32); y = tr["y"].to_numpy().astype(int); st_tr = tr["street_n"].to_numpy()
    n0 = len(F0)
    # split by HAND so the sibling rows of one action (different j) never straddle train / validation / holdout
    hh = (tr["hand_id"].hash(seed=7) % 10).to_numpy()
    mask = hh < 8; val = hh == 8; hold_m = hh == 9
    par = dict(objective="multiclass", num_class=5, n_estimators=600, learning_rate=0.05, num_leaves=63,
               min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=N_JOBS, verbose=-1, random_state=SEED)
    models = {}
    for sv in (0, 3, 4, 5):
        trm = mask & (st_tr == sv); vm = val & (st_tr == sv); hm = np.where(hold_m & (st_tr == sv))[0]
        es = [lgb.early_stopping(30, verbose=False)]
        m0 = lgb.LGBMClassifier(**par).fit(X1[trm][:, :n0], y[trm], eval_set=[(X1[vm][:, :n0], y[vm])], callbacks=es)
        m1 = lgb.LGBMClassifier(**par).fit(X1[trm], y[trm], eval_set=[(X1[vm], y[vm])], callbacks=es)
        p0 = m0.predict_proba(X1[hm][:, :n0]); p1 = m1.predict_proba(X1[hm])
        print(f"street {sv}: n={trm.sum()} trees={m0.best_iteration_}/{m1.best_iteration_}  holdout logloss P0={log_loss(y[hm], p0, labels=range(5)):.4f}  "
              f"P1={log_loss(y[hm], p1, labels=range(5)):.4f}  mean llr={np.mean(np.log(np.clip(p1[np.arange(len(hm)), y[hm]], 1e-6, 1)) - np.log(np.clip(p0[np.arange(len(hm)), y[hm]], 1e-6, 1))):.4f}", flush=True)
        models[sv] = (m0, m1)
    del tr, X1

    # ---- score every (action, j) row, bucket by bucket
    parts = []
    for b in range(NB):
        r = expand(act.filter(pl.col("hb") == b))
        X = r.select(F1).to_numpy().astype(np.float32); yy = r["y"].to_numpy().astype(int); sv_all = r["street_n"].to_numpy()
        llr = np.zeros(len(yy), np.float32); p0a = np.zeros(len(yy), np.float32); p0f = np.zeros(len(yy), np.float32)
        p1a = np.zeros(len(yy), np.float32); p1f = np.zeros(len(yy), np.float32)
        for sv, (m0, m1) in models.items():
            mk = sv_all == sv
            if not mk.any():
                continue
            p0 = m0.predict_proba(X[mk][:, :n0]); p1 = m1.predict_proba(X[mk])
            ym = yy[mk]; ar = np.arange(mk.sum())
            llr[mk] = np.log(np.clip(p1[ar, ym], 1e-6, 1)) - np.log(np.clip(p0[ar, ym], 1e-6, 1))
            p0a[mk] = p0[:, 3] + p0[:, 4]; p1a[mk] = p1[:, 3] + p1[:, 4]; p0f[mk] = p0[:, 0]; p1f[mk] = p1[:, 0]
        parts.append(r.select("hand_id", "action_no", "pid", "pid_j", "phase", "y", "street_n", "j_alive", "j_beats", "j_hr_pct").with_columns(
            llr=pl.Series(llr), p0_aggr=pl.Series(p0a), p1_aggr=pl.Series(p1a), p0_fold=pl.Series(p0f), p1_fold=pl.Series(p1f)))
        print(f"bucket {b}: {len(yy)} rows  mean llr={llr.mean():.4f}  {time.time()-t:.0f}s", flush=True)
    import pickle
    pickle.dump({"models": models, "F0": F0, "F1": F1}, open(WORK / "pip_models.pkl", "wb"))
    out = pl.concat(parts)
    out.write_parquet(WORK / "pip_actions.parquet")
    print("build done", out.shape, f"{time.time()-t:.0f}s")


def agg():
    """Per-pair features: (1) episodic hidden-card llr per hand, (2) a dependence test between i's action
    residual (action - P0) and the shift an informed honest player would make (P1 - P0), over all of i's
    actions while j is still in the hand. Honest: slope 0. Soft play: negative. Dumping: positive.
    Uses the same hand subsample as features.py."""
    t = time.time()
    lf = subsample(pl.scan_parquet(WORK / "pip_actions.parquet"))
    # ---- (1) per hand, per ordered pair
    per_i = lf.group_by("hand_id", "pid").agg(llr_all=pl.col("llr").sum(), n_all=pl.len())
    per_ij = lf.group_by("hand_id", "pid", "pid_j", "phase").agg(
        llr=pl.col("llr").sum(), n=pl.len(), llr_max=pl.col("llr").max(),
        llr_al=(pl.col("llr") * pl.col("j_alive")).sum(), n_al=pl.col("j_alive").sum())
    per_ij = per_ij.join(per_i, on=["hand_id", "pid"]).with_columns(
        llr_oth=(pl.col("llr_all") - pl.col("llr")), n_oth=(pl.col("n_all") - pl.col("n")))
    ab = per_ij.filter(pl.col("pid") < pl.col("pid_j")).rename({"pid": "pid_a", "pid_j": "pid_b"})
    ba = per_ij.filter(pl.col("pid") > pl.col("pid_j")).rename({"pid": "pid_b", "pid_j": "pid_a"})
    cols = ["llr", "n", "llr_max", "llr_al", "n_al", "llr_oth", "n_oth"]
    h = ab.select(["hand_id", "pid_a", "pid_b", "phase"] + [pl.col(c).alias(c + "_ab") for c in cols]).join(
        ba.select(["hand_id", "pid_a", "pid_b"] + [pl.col(c).alias(c + "_ba") for c in cols]), on=["hand_id", "pid_a", "pid_b"], how="full", coalesce=True)
    h = h.with_columns([pl.col(c + s).fill_null(0.0) for c in cols for s in ("_ab", "_ba")])
    h = h.with_columns(hl=pl.col("llr_ab") + pl.col("llr_ba"), hl_al=pl.col("llr_al_ab") + pl.col("llr_al_ba"))
    g1 = h.group_by("pid_a", "pid_b", "phase").agg(
        pip_shared=pl.len(),
        pip_sum=pl.col("hl").sum(), pip_hmax=pl.col("hl").max(), pip_top3=pl.col("hl").top_k(3).mean(), pip_top5=pl.col("hl").top_k(5).mean(),
        pip_r05=(pl.col("hl") > 0.5).mean(), pip_al_sum=pl.col("hl_al").sum(), pip_al_top3=pl.col("hl_al").top_k(3).mean(),
        pip_al_min3=pl.col("hl_al").bottom_k(3).mean(),
        pip_ab_pa=pl.col("llr_ab").sum() / pl.max_horizontal(pl.col("n_ab").sum(), 1),
        pip_ba_pa=pl.col("llr_ba").sum() / pl.max_horizontal(pl.col("n_ba").sum(), 1),
        pip_oth_a=pl.col("llr_oth_ab").sum() / pl.max_horizontal(pl.col("n_oth_ab").sum(), 1),
        pip_oth_b=pl.col("llr_oth_ba").sum() / pl.max_horizontal(pl.col("n_oth_ba").sum(), 1),
        pip_amax=pl.max_horizontal(pl.col("llr_max_ab"), pl.col("llr_max_ba")).max(),
    ).with_columns(pip_diff_a=pl.col("pip_ab_pa") - pl.col("pip_oth_a"), pip_diff_b=pl.col("pip_ba_pa") - pl.col("pip_oth_b")
    ).with_columns(pip_diff=pl.col("pip_diff_a") + pl.col("pip_diff_b"), pip_diff_min=pl.min_horizontal("pip_diff_a", "pip_diff_b"))
    # ---- (2) dependence test on rows where j is still in the hand
    d = lf.filter(pl.col("j_alive") == 1).with_columns(
        ra=(pl.col("y") >= 3).cast(pl.Float32) - pl.col("p0_aggr"), da=pl.col("p1_aggr") - pl.col("p0_aggr"),
        rf=(pl.col("y") == 0).cast(pl.Float32) - pl.col("p0_fold"), df=pl.col("p1_fold") - pl.col("p0_fold"),
        post=(pl.col("street_n") > 0).cast(pl.Float32), jb=(pl.col("j_beats") == 1).cast(pl.Float32))

    def suff(prefix, w, n):   # sufficient statistics for corr(r, d) under row weight w (1 or post)
        return [n.alias(prefix + "n")] + [
            (w * pl.col(a)).sum().alias(prefix + a) for a in ("ra", "da", "rf", "df")] + [
            (w * pl.col(a) * pl.col(b)).sum().alias(prefix + a + b) for a, b in (("ra", "ra"), ("da", "da"), ("ra", "da"), ("rf", "rf"), ("df", "df"), ("rf", "df"))]
    stats = d.group_by("pid", "pid_j", "phase").agg(
        suff("s_", pl.lit(1.0), pl.len().cast(pl.Float64)) + suff("p_", pl.col("post"), pl.col("post").sum()) +
        [(pl.col("jb") * pl.col("ra")).sum().alias("jb_ra"), pl.col("jb").sum().alias("jb_n"),
         ((1 - pl.col("jb")) * pl.col("ra")).sum().alias("nb_ra"), (1 - pl.col("jb")).sum().alias("nb_n"),
         (pl.col("jb") * pl.col("rf")).sum().alias("jb_rf"), ((1 - pl.col("jb")) * pl.col("rf")).sum().alias("nb_rf")])
    sc = [c for c in stats.collect_schema().names() if c not in ("pid", "pid_j", "phase")]
    sab = stats.filter(pl.col("pid") < pl.col("pid_j")).rename({"pid": "pid_a", "pid_j": "pid_b"}).select(["pid_a", "pid_b", "phase"] + [pl.col(c).alias(c + "_ab") for c in sc])
    sba = stats.filter(pl.col("pid") > pl.col("pid_j")).rename({"pid": "pid_b", "pid_j": "pid_a"}).select(["pid_a", "pid_b", "phase"] + [pl.col(c).alias(c + "_ba") for c in sc])
    g2 = sab.join(sba, on=["pid_a", "pid_b", "phase"], how="full", coalesce=True).with_columns([pl.col(c + s).fill_null(0.0) for c in sc for s in ("_ab", "_ba")])

    def corr_feats(g, pre, r, dd, tag):
        """corr / slope / t of residual r on shift dd from sufficient statistics, for ab, ba and pooled."""
        out = []
        for side in ("_ab", "_ba", ""):
            if side:
                n, sr, sd, srr, sdd, srd = [pl.col(pre + c + side) for c in ("n", r, dd, r + r, dd + dd, r + dd)]
            else:
                n, sr, sd, srr, sdd, srd = [pl.col(pre + c + "_ab") + pl.col(pre + c + "_ba") for c in ("n", r, dd, r + r, dd + dd, r + dd)]
            n1 = pl.max_horizontal(n, 1)
            cov = srd / n1 - (sr / n1) * (sd / n1); vr = srr / n1 - (sr / n1) ** 2; vd = sdd / n1 - (sd / n1) ** 2
            corr = cov / (vr.sqrt() * vd.sqrt() + 1e-6); slope = cov / (vd + 1e-6)
            tst = corr * ((n - 2).clip(0) / (1 - corr ** 2 + 1e-6)).sqrt()
            nm = f"pip_{tag}{side or '_p'}"
            out += [corr.alias(nm + "_corr"), slope.alias(nm + "_slope"), tst.alias(nm + "_t")]
        return g.with_columns(out)
    for pre, tag in (("s_", "a"), ("p_", "pa")):
        g2 = corr_feats(g2, pre, "ra", "da", tag)
    for pre, tag in (("s_", "f"), ("p_", "pf")):
        g2 = corr_feats(g2, pre, "rf", "df", tag)
    g2 = g2.with_columns(
        pip_a_tmin=pl.min_horizontal("pip_a_ab_t", "pip_a_ba_t"), pip_a_tmax=pl.max_horizontal("pip_a_ab_t", "pip_a_ba_t"),
        pip_f_tmin=pl.min_horizontal("pip_f_ab_t", "pip_f_ba_t"), pip_f_tmax=pl.max_horizontal("pip_f_ab_t", "pip_f_ba_t"),
        pip_a_tabs=pl.max_horizontal(pl.col("pip_a_p_t").abs(), pl.col("pip_a_ab_t").abs(), pl.col("pip_a_ba_t").abs()),
        pip_f_tabs=pl.max_horizontal(pl.col("pip_f_p_t").abs(), pl.col("pip_f_ab_t").abs(), pl.col("pip_f_ba_t").abs()),
        # residual aggression / folding when j is ahead minus when j is behind (pooled over both directions)
        pip_beat_ra=(pl.col("jb_ra_ab") + pl.col("jb_ra_ba")) / pl.max_horizontal(pl.col("jb_n_ab") + pl.col("jb_n_ba"), 1)
                    - (pl.col("nb_ra_ab") + pl.col("nb_ra_ba")) / pl.max_horizontal(pl.col("nb_n_ab") + pl.col("nb_n_ba"), 1),
        pip_beat_rf=(pl.col("jb_rf_ab") + pl.col("jb_rf_ba")) / pl.max_horizontal(pl.col("jb_n_ab") + pl.col("jb_n_ba"), 1)
                    - (pl.col("nb_rf_ab") + pl.col("nb_rf_ba")) / pl.max_horizontal(pl.col("nb_n_ab") + pl.col("nb_n_ba"), 1),
        pip_dep_n=pl.col("s_n_ab") + pl.col("s_n_ba"),
    )
    g2 = g2.select(["pid_a", "pid_b", "phase"] + [c for c in g2.collect_schema().names() if c.startswith("pip_")])
    out = g1.join(g2, on=["pid_a", "pid_b", "phase"], how="left").filter(pl.col("pip_shared") >= MIN_SHARED * FRAC * 0.5)
    for phase in ("development", "evaluation"):
        g = out.filter(pl.col("phase") == phase).drop("phase", "pip_shared").sort("pid_a", "pid_b").collect()
        sfx = SUFFIX if phase == "development" else ""
        g.write_parquet(WORK / f"pip_{phase}{sfx}.parquet")
        print(phase, g.shape, f"{time.time()-t:.0f}s", flush=True)
        if FRAC < 1.0:
            break


def hand_table():
    """Per (hand, pair) hidden-card features for the hand-level PU model / evidence ranker (no subsample)."""
    t = time.time()
    lf = pl.scan_parquet(WORK / "pip_actions.parquet").with_columns(
        ra=(pl.col("y") >= 3).cast(pl.Float32) - pl.col("p0_aggr"), da=pl.col("p1_aggr") - pl.col("p0_aggr"),
        rf=(pl.col("y") == 0).cast(pl.Float32) - pl.col("p0_fold"), df=pl.col("p1_fold") - pl.col("p0_fold"))
    per_ij = lf.group_by("hand_id", "pid", "pid_j").agg(
        llr=pl.col("llr").sum(), llr_al=(pl.col("llr") * pl.col("j_alive")).sum(), llr_max=pl.col("llr").max(),
        rd_a=(pl.col("ra") * pl.col("da") * pl.col("j_alive")).sum(), rd_f=(pl.col("rf") * pl.col("df") * pl.col("j_alive")).sum(),
        beat_rf=(pl.col("rf") * (pl.col("j_beats") == 1) * pl.col("j_alive")).sum(),
        beat_ra=(pl.col("ra") * (pl.col("j_beats") == 1) * pl.col("j_alive")).sum())
    cols = ["llr", "llr_al", "llr_max", "rd_a", "rd_f", "beat_rf", "beat_ra"]
    ab = per_ij.filter(pl.col("pid") < pl.col("pid_j")).rename({"pid": "pid_a", "pid_j": "pid_b"}).select(["hand_id", "pid_a", "pid_b"] + [pl.col(c).alias("ph_" + c + "_ab") for c in cols])
    ba = per_ij.filter(pl.col("pid") > pl.col("pid_j")).rename({"pid": "pid_b", "pid_j": "pid_a"}).select(["hand_id", "pid_a", "pid_b"] + [pl.col(c).alias("ph_" + c + "_ba") for c in cols])
    h = ab.join(ba, on=["hand_id", "pid_a", "pid_b"], how="full", coalesce=True)
    h = h.with_columns([pl.col("ph_" + c + s).fill_null(0.0).cast(pl.Float32) for c in cols for s in ("_ab", "_ba")])
    h = h.with_columns([(pl.col("ph_" + c + "_ab") + pl.col("ph_" + c + "_ba")).alias("ph_" + c) for c in cols])
    h = h.with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32)).sort("hand_id", "pid_a", "pid_b").collect()
    h.write_parquet(WORK / "pip_hand.parquet")
    print("hand table", h.shape, f"{time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    if "--agg" in sys.argv:
        agg()
    if "--hand" in sys.argv:
        hand_table()
