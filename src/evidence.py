"""Step 4: evidence hand ranker.

Trains a LightGBM classifier on (pair, hand) rows of development positive pairs
(planted evidence = 1) with GroupKFold by pair, reports MAP@5, then fits on all
positives and scores every (pair, hand) of the evaluation candidate pairs.
"""
import glob, time, sys, os
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from metrics import ap_at_5

HAND_FEATS = None  # set at runtime


def hand_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Derive symmetric per (pair, hand) features from the pairhand table."""
    n_facing = pl.col("v_n_ab") + pl.col("v_n_ba")
    lf = lf.with_columns(
        transfer=pl.max_horizontal("t_ab", "t_ba"),
        loser_net=pl.min_horizontal("net_bb_a", "net_bb_b"),
        contrib_sum=pl.col("contrib_bb_a") + pl.col("contrib_bb_b"),
        contrib_min=pl.min_horizontal("contrib_bb_a", "contrib_bb_b"),
        v_n=n_facing,
        v_call=pl.col("v_f_call_ab") + pl.col("v_f_call_ba"),
        v_fold=pl.col("v_f_fold_ab") + pl.col("v_f_fold_ba"),
        v_raise=pl.col("v_f_raise_ab") + pl.col("v_f_raise_ba"),
        v_allin=pl.col("v_f_allin_ab") + pl.col("v_f_allin_ba"),
        v_strong_fold=pl.col("v_f_strong_fold_ab") + pl.col("v_f_strong_fold_ba"),
        v_weak_call=pl.col("v_f_weak_call_ab") + pl.col("v_f_weak_call_ba"),
        v_weak_aggr=pl.col("v_f_weak_aggr_ab") + pl.col("v_f_weak_aggr_ba"),
        v_raise_multi=pl.col("v_f_raise_multi_ab") + pl.col("v_f_raise_multi_ba"),
        v_call_hu=pl.col("v_f_call_hu_ab") + pl.col("v_f_call_hu_ba"),
        v_fold_hu=pl.col("v_f_fold_hu_ab") + pl.col("v_f_fold_hu_ba"),
        v_tocall=pl.col("v_f_tocall_bb_ab") + pl.col("v_f_tocall_bb_ba"),
        v_call_amt=pl.col("v_f_call_amt_bb_ab") + pl.col("v_f_call_amt_bb_ba"),
        hu_check=pl.col("hu_ab") * (pl.col("hu_check_a") + pl.col("hu_check_b")),
        hu_aggr=pl.col("hu_ab") * (pl.col("hu_aggr_a") + pl.col("hu_aggr_b")),
        hu_allin=pl.col("hu_ab") * (pl.col("hu_allin_a") + pl.col("hu_allin_b")),
        hu_call=pl.col("hu_ab") * (pl.col("hu_call_a") + pl.col("hu_call_b")),
        hu_actn=pl.col("hu_ab") * (pl.col("hu_act_a") + pl.col("hu_act_b")),
        o_fold=pl.col("o_fold_a") + pl.col("o_fold_b"),
        o_call=pl.col("o_call_a") + pl.col("o_call_b"),
        o_n=pl.col("o_n_a") + pl.col("o_n_b"),
        aggr_sum=pl.col("n_raise_a") + pl.col("n_raise_b"),
        aggr_multi_sum=pl.col("aggr_multi_a") + pl.col("aggr_multi_b"),
        aggr_amt=pl.col("aggr_amt_bb_a") + pl.col("aggr_amt_bb_b"),
        allin_sum=pl.col("n_allin_a") + pl.col("n_allin_b"),
        n_act=pl.col("n_act_a") + pl.col("n_act_b"),
        chen_max=pl.max_horizontal("chen_a", "chen_b"), chen_min=pl.min_horizontal("chen_a", "chen_b"),
        loser_chen=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("chen_a")).otherwise(pl.col("chen_b")),
        winner_chen=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("chen_b")).otherwise(pl.col("chen_a")),
        stack_min=pl.min_horizontal("stack_bb_a", "stack_bb_b"),
        weak_aggr_sum=pl.col("weak_aggr_a") + pl.col("weak_aggr_b"),
        pre_raise_sum=pl.col("pre_raise_a") + pl.col("pre_raise_b"),
        pre_call_sum=pl.col("pre_call_a") + pl.col("pre_call_b"),
        max_amt=pl.max_horizontal("max_amt_bb_a", "max_amt_bb_b"),
        one_won=pl.max_horizontal("won_a", "won_b"),
        sd_any=pl.max_horizontal("sd_a", "sd_b"),
        pol_surprise=pl.col("surprise_a") + pl.col("surprise_b"),
        pol_surprise_max=pl.max_horizontal("surprise_a", "surprise_b"),
        pol_vs_partner=pl.col("v_surprise_ab") + pl.col("v_surprise_ba"),
        pol_vs_other=(pl.col("surprise_a") + pl.col("surprise_b")) - (pl.col("v_surprise_ab") + pl.col("v_surprise_ba")),
        pol_fold_vs_partner=pl.col("v_surp_fold_ab") + pl.col("v_surp_fold_ba"),
        pol_call_vs_partner=pl.col("v_surp_call_ab") + pl.col("v_surp_call_ba"),
        pol_aggr_vs_partner=pl.col("v_surp_aggr_ab") + pl.col("v_surp_aggr_ba"),
        pol_passive_vs_partner=pl.col("v_dev_passive_ab") + pl.col("v_dev_passive_ba"),
        pol_devfold_vs_partner=pl.col("v_dev_fold_ab") + pl.col("v_dev_fold_ba"),
        polA_surprise=pl.col("al_surprise_ab") + pl.col("al_surprise_ba"),
        polA_passive=pl.col("al_dev_passive_ab") + pl.col("al_dev_passive_ba"),
        polA_fold=pl.col("al_surp_fold_ab") + pl.col("al_surp_fold_ba"),
        polA_call=pl.col("al_surp_call_ab") + pl.col("al_surp_call_ba"),
        polA_aggr=pl.col("al_surp_aggr_ab") + pl.col("al_surp_aggr_ba"),
        polA_n=pl.col("al_n_ab") + pl.col("al_n_ba"),
        mx_surprise=pl.max_horizontal("mx_surprise_a", "mx_surprise_b"), mx_surprise_sum=pl.col("mx_surprise_a") + pl.col("mx_surprise_b"),
        mx_surprise_loser=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("mx_surprise_a")).otherwise(pl.col("mx_surprise_b")),
        mx_surprise_winner=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("mx_surprise_b")).otherwise(pl.col("mx_surprise_a")),
        mx_passive=pl.max_horizontal("mx_dev_passive_a", "mx_dev_passive_b"), mx_fold=pl.max_horizontal("mx_dev_fold_a", "mx_dev_fold_b"),
        mx_aggr=pl.max_horizontal("mx_surp_aggr_a", "mx_surp_aggr_b"), mx_call=pl.max_horizontal("mx_surp_call_a", "mx_surp_call_b"),
        mx_facing=pl.max_horizontal("mx_surprise_facing_a", "mx_surprise_facing_b"),
        mx_pos_loser=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("mx_surprise_pos_a")).otherwise(pl.col("mx_surprise_pos_b")),
        mx_street_loser=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("mx_surprise_street_a")).otherwise(pl.col("mx_surprise_street_b")),
        mx_street_max=pl.max_horizontal("mx_surprise_street_a", "mx_surprise_street_b"),
        a_lost=(pl.col("net_bb_a") < pl.col("net_bb_b")).cast(pl.Float32), a_first=pl.col("a_first_aggr").cast(pl.Float32),
        a_sd=pl.col("sd_a").cast(pl.Float32), a_folded=pl.col("folded_a").cast(pl.Float32),
        a_won=pl.col("won_a").cast(pl.Float32), a_contrib_more=(pl.col("contrib_bb_a") > pl.col("contrib_bb_b")).cast(pl.Float32),
        a_stack_more=(pl.col("stack_bb_a") > pl.col("stack_bb_b")).cast(pl.Float32), a_chen_higher=(pl.col("chen_a") > pl.col("chen_b")).cast(pl.Float32),
        a_more_actions=(pl.col("n_act_a") > pl.col("n_act_b")).cast(pl.Float32), a_raised=(pl.col("n_raise_a") > 0).cast(pl.Float32),
        b_raised=(pl.col("n_raise_b") > 0).cast(pl.Float32), a_allin=(pl.col("n_allin_a") > 0).cast(pl.Float32),
        a_vpip=pl.col("vpip_a").cast(pl.Float32), b_vpip=pl.col("vpip_b").cast(pl.Float32), a_hu_check=pl.col("hu_check_a").cast(pl.Float32),
        iso_over_limp=pl.max_horizontal("iso_over_limp_a", "iso_over_limp_b"),
        fold_best=pl.max_horizontal("a_fold_best", "b_fold_best"),
        fold_better=pl.max_horizontal("a_fold_better", "b_fold_better"),
        best_any=pl.max_horizontal("a_best", "b_best"),
        hr_gap_abs=pl.col("hr_gap").abs(),
        loser_hr=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("hr_a")).otherwise(pl.col("hr_b")),
        winner_hr=pl.when(pl.col("net_bb_a") <= pl.col("net_bb_b")).then(pl.col("hr_b")).otherwise(pl.col("hr_a")),
        v_fold_post=pl.col("v_f_fold_post_ab") + pl.col("v_f_fold_post_ba"),
        v_call_post=pl.col("v_f_call_post_ab") + pl.col("v_f_call_post_ba"),
        v_raise_post=pl.col("v_f_raise_post_ab") + pl.col("v_f_raise_post_ba"),
        v_fold_river=pl.col("v_f_fold_river_ab") + pl.col("v_f_fold_river_ba"),
        v_call_river=pl.col("v_f_call_river_ab") + pl.col("v_f_call_river_ba"),
        aggr_pre_sum=pl.col("aggr_pre_a") + pl.col("aggr_pre_b"),
        aggr_post_sum=pl.col("aggr_post_a") + pl.col("aggr_post_b"),
        aggr_river_sum=pl.col("aggr_river_a") + pl.col("aggr_river_b"),
        first_aggr_any=pl.max_horizontal("a_first_aggr", "b_first_aggr"),
        v_fold_after_aggr=pl.col("v_f_fold_after_aggr_ab") + pl.col("v_f_fold_after_aggr_ba"),
        v_raise_pre_multi=pl.col("v_f_raise_pre_multi_ab") + pl.col("v_f_raise_pre_multi_ba"),
        v_fold_pre=pl.col("v_f_fold_pre_ab") + pl.col("v_f_fold_pre_ba"),
        pre_weak_raise_sum=pl.col("pre_weak_raise_a") + pl.col("pre_weak_raise_b"),
        fold_after_aggr_sum=pl.col("f_fold_after_aggr_a") + pl.col("f_fold_after_aggr_b"),
        weak_first_aggr=(pl.col("a_first_aggr") * (pl.col("chen_a") <= 3).cast(pl.Float32) + pl.col("b_first_aggr") * (pl.col("chen_b") <= 3).cast(pl.Float32)),
        pair_raise_war=((pl.col("n_pre_raises") >= 3) & (pl.col("aggr_pre_a") > 0) & (pl.col("aggr_pre_b") > 0)).cast(pl.Float32),
    )
    return lf


FEATS = ["transfer", "loser_net", "contrib_sum", "contrib_min", "gap_bb", "both_vpip", "both_sd", "one_fold", "hu_ab",
         "both_aggr", "both_aggr_multi", "pot_bb", "players_at_showdown", "v_n", "v_call", "v_fold", "v_raise", "v_allin",
         "v_strong_fold", "v_weak_call", "v_weak_aggr", "v_raise_multi", "v_call_hu", "v_fold_hu", "v_tocall", "v_call_amt",
         "hu_check", "hu_aggr", "hu_allin", "hu_call", "hu_actn", "o_fold", "o_call", "o_n", "aggr_sum", "aggr_multi_sum",
         "aggr_amt", "allin_sum", "n_act", "chen_max", "chen_min", "loser_chen", "winner_chen", "stack_min", "weak_aggr_sum",
         "pre_raise_sum", "pre_call_sum", "max_amt", "one_won", "sd_any", "seat_dist", "pos_frac",
         "iso_over_limp", "fold_best", "fold_better", "best_any", "hr_gap_abs", "loser_hr", "winner_hr", "v_fold_post", "v_call_post",
         "v_raise_post", "v_fold_river", "v_call_river", "aggr_pre_sum", "aggr_post_sum", "aggr_river_sum", "first_aggr_any",
         "checkdown", "iso_then_hu", "hu_fold_best", "hu_pot_start", "n_hand_actions", "has_board",
         "v_fold_after_aggr", "v_raise_pre_multi", "v_fold_pre", "pre_weak_raise_sum", "fold_after_aggr_sum", "weak_first_aggr",
         "pair_raise_war", "n_pre_raises", "n_raisers"]
POL_FEATS = ["pol_surprise", "pol_surprise_max", "pol_vs_partner", "pol_vs_other", "pol_fold_vs_partner",
             "pol_call_vs_partner", "pol_aggr_vs_partner", "pol_passive_vs_partner", "pol_devfold_vs_partner",
             "polA_surprise", "polA_passive", "polA_fold", "polA_call", "polA_aggr", "polA_n"]
if os.environ.get("POL", "1") == "1":
    FEATS = FEATS + POL_FEATS


# per-hand maxima of single-action deviations (ranker only; the hand-PU keeps its feature list): EV_MX=1 to enable
MX_FEATS = ["mx_surprise", "mx_surprise_sum", "mx_surprise_loser", "mx_surprise_winner", "mx_passive", "mx_fold", "mx_aggr", "mx_call",
            "mx_facing", "mx_pos_loser", "mx_street_loser", "mx_street_max"]
if os.environ.get("EV_MX", "0") == "1":
    FEATS = FEATS + MX_FEATS
DIR_FEATS = ["a_lost", "a_first", "a_sd", "a_folded"]
DIR_MORE = ["a_won", "a_contrib_more", "a_stack_more", "a_chen_higher", "a_more_actions", "a_raised", "b_raised", "a_allin", "a_vpip", "b_vpip", "a_hu_check"]      # direction-carrying hand properties (which partner lost / led / showed / folded)
if os.environ.get("EV_DIR", "0") == "1":
    FEATS = FEATS + DIR_FEATS
REL_COLS = []   # within-pair relative features did not help LambdaRank (MAP@5 0.628 without vs 0.622 with)

# Second stage. 93% of the planted hands are already inside the top 20 of the first stage, so the
# remaining loss is ordering, not detection. The evidence hands of a pair resemble each other
# (same seat distance, same showdown pattern), which no per-hand feature can see, so the second
# stage is given each hand's agreement with the rest of that pair's shortlist.
S1_SEEDS = tuple(int(x) for x in os.environ.get("EV_S1_SEEDS", "42,7,2024").split(","))   # stage-1 family rankers (and the ET set)
S2_SEEDS = tuple(int(x) for x in os.environ.get("EV_S2_SEEDS", "42").split(","))          # stage-2 re-rankers
STAGE2_K = int(os.environ.get("STAGE2_K", "12"))      # 12: MAP@5 0.6785 vs 0.6655 at 20 (paired sweep 2026-09-13)
STAGE2_TRUNC = int(os.environ.get("STAGE2_TRUNC", "10"))
CONS_PROPS = ["hu_ab", "both_sd", "sd_any", "has_board", "players_at_showdown", "seat_dist", "one_won",
              "checkdown", "transfer", "pot_bb", "v_n", "polA_n", "pol_vs_partner", "fold_best",
              "aggr_sum", "contrib_min", "pos_frac",
              "pol_fold_vs_partner",   # +0.004 blended MAP@5, consistent over three stage-2 seed sets (2026-09-16)
              # direction-carrying properties: a pair's planted hands share WHO lost / led / showed down / folded.
              # +0.016 blended MAP@5 on two stage-2 seed sets (cons_dir.py, 2026-09-16)
              "a_lost", "a_first", "a_sd", "a_folded"]


def consensus(df):
    """Leave-one-out agreement of each hand with the other shortlisted hands of its pair."""
    out, names = {}, []
    for c in CONS_PROPS:
        g = df.groupby("pair_id")[c]
        loo = (g.transform("sum") - df[c]) / np.maximum(g.transform("size") - 1, 1)
        sd = g.transform("std") + 1e-6
        out["cz_" + c] = (df[c] - loo) / sd
        out["cd_" + c] = -(df[c] - loo).abs()
        names += ["cz_" + c, "cd_" + c]
    return pd.DataFrame(out, index=df.index), names
REL_FEATS = [c + "_rk" for c in REL_COLS] + [c + "_z" for c in REL_COLS]


def add_relative(lf: pl.LazyFrame, key=("pid_a", "pid_b")) -> pl.LazyFrame:
    key = list(key)
    exprs = []
    for c in REL_COLS:
        exprs.append((pl.col(c).rank(method="average").over(key) / pl.len().over(key)).cast(pl.Float32).alias(c + "_rk"))
        exprs.append(((pl.col(c) - pl.col(c).mean().over(key)) / (pl.col(c).std().over(key) + 1e-6)).cast(pl.Float32).alias(c + "_z"))
    return lf.with_columns(exprs)


def load_pairhand(phase, pairs: pd.DataFrame, tid_lo=None, tid_hi=None):
    lf = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == phase)
    if tid_lo is not None:    # table chunk (pairs never span tables, so per-chunk processing is exact)
        lf = lf.filter((pl.col("tid") >= tid_lo) & (pl.col("tid") < tid_hi))
    keys = pl.DataFrame(pairs[["pid_a", "pid_b"]]).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
    lf = lf.join(keys.lazy(), on=["pid_a", "pid_b"], how="inner")
    lf = hand_features(lf)
    key = ["pid_a", "pid_b"]
    lf = lf.sort(key + ["started_at"]).with_columns(
        pos_frac=(pl.int_range(pl.len()).over(key) / pl.len().over(key)).cast(pl.Float32)
    )
    lf = add_relative(lf)
    extra = [c for c in DIR_FEATS + DIR_MORE if c not in FEATS]     # consensus-only columns (not ranker inputs unless EV_DIR=1)
    return lf.select(key + ["hand_id", "started_at"] + FEATS + REL_FEATS + extra).collect()


def map5_from_scores(df: pd.DataFrame, score: np.ndarray, rel: dict):
    d = df.assign(s=score).sort_values(["pair_id", "s", "started_at"], ascending=[True, False, True])
    top = d.groupby("pair_id").head(5)
    res = []
    for pid, g in top.groupby("pair_id"):
        res.append(ap_at_5(g.hand_id.tolist(), rel.get(pid, set())))
    return float(np.mean(res))


def main():
    t = time.time()
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    pos = lab[lab.label == 1]
    ev = pd.read_csv(DATA / "development_evidence.csv")
    rel = ev.groupby("pair_id").hand_id.apply(set).to_dict()
    ph = load_pairhand("development", pos).to_pandas()
    ph = ph.merge(pos[["pid_a", "pid_b", "pair_id", "behavior_family"]], on=["pid_a", "pid_b"])
    ph["y"] = [h in rel[p] for p, h in zip(ph.pair_id, ph.hand_id)]
    print("dev positive pair-hands", ph.shape, "evidence rows", ph.y.sum(), f"{time.time()-t:.0f}s", flush=True)
    X = ph[FEATS].values.astype(np.float32); y = ph.y.values.astype(int); grp = ph.pair_id.values
    params = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=5.0, n_jobs=N_JOBS, verbose=-1, random_state=SEED)
    oof = np.zeros(len(ph)); imp = np.zeros(len(FEATS))
    for tr, va in GroupKFold(5).split(X, y, grp):
        m = lgb.LGBMClassifier(**params).fit(X[tr], y[tr]); oof[va] = m.predict_proba(X[va])[:, 1]; imp += m.feature_importances_
    print(f"hand ranker OOF AUC={roc_auc_score(y, oof):.4f}  MAP@5={map5_from_scores(ph, oof, rel):.4f}")
    for f in FAMILIES:
        mk = ph.behavior_family == f
        print(f"   {f}: MAP@5={map5_from_scores(ph[mk], oof[mk], rel):.4f}")
    print(pd.Series(imp, index=FEATS).sort_values(ascending=False).head(15))
    # family-specific rankers (family known in dev; in eval use predicted family)
    oof_f = np.zeros(len(ph))
    for f in FAMILIES:
        mk = (ph.behavior_family == f).values
        for tr, va in GroupKFold(5).split(X[mk], y[mk], grp[mk]):
            idx = np.where(mk)[0]
            m = lgb.LGBMClassifier(**params).fit(X[idx[tr]], y[idx[tr]]); oof_f[idx[va]] = m.predict_proba(X[idx[va]])[:, 1]
    print(f"family-specific rankers: MAP@5={map5_from_scores(ph, oof_f, rel):.4f}")
    for f in FAMILIES:
        mk = ph.behavior_family == f
        print(f"   {f}: MAP@5={map5_from_scores(ph[mk], oof_f[mk], rel):.4f}")
    # fit final models
    models = {"all": lgb.LGBMClassifier(**params).fit(X, y)}
    for f in FAMILIES:
        mk = (ph.behavior_family == f).values
        models[f] = lgb.LGBMClassifier(**params).fit(X[mk], y[mk])
    import pickle
    pickle.dump(models, open(WORK / "evidence_models.pkl", "wb"))
    # extra hand-level scores (hand-PU, sequence PU, GRU evidence), OOF for these positive pairs
    for fn, keys, drop in [("handpu_train_oof.parquet", ["pair_id", "hand_id"], ["pid_a", "pid_b"]), ("handseq_dev_hands.parquet", ["pid_a", "pid_b", "hand_id"], []),
                           ("seq_evidence_dev_oof.parquet", ["pair_id", "hand_id"], ["behavior_family", "y"])]:
        if (WORK / fn).exists():
            ex = pd.read_parquet(WORK / fn).drop(columns=drop, errors="ignore")
            ph = ph.merge(ex, on=keys, how="left")
    SCORE_FEATS = [c for c in ["s_pu", "s_pu_coor", "s_pu_dire", "s_pu_soft", "s_seq", "s_seq_coor", "s_seq_dire", "s_seq_soft", "s_gru"] if c in ph.columns]
    ph[SCORE_FEATS] = ph[SCORE_FEATS].fillna(0.0)
    print("ranker extra score features:", SCORE_FEATS, flush=True)
    # LambdaRank rankers with within-pair relative features (used for evidence retrieval)
    # extra_trees: MAP@5 0.654 -> 0.674 on the paired 3-seed CV (2026-09-15); EV_ET=0 restores the pre-v39 ranker
    EV_ET = os.environ.get("EV_ET", "0") == "1"
    CS0 = float(os.environ.get("EV_COLSAMPLE", "0.5" if EV_ET else "0.7"))
    rk = dict(objective="lambdarank", lambdarank_truncation_level=10, label_gain=[0, 1], n_estimators=500, learning_rate=0.03,
              num_leaves=15, min_child_samples=40, colsample_bytree=CS0, reg_lambda=5.0, n_jobs=N_JOBS, verbose=-1, random_state=SEED, extra_trees=EV_ET)
    RF = FEATS + REL_FEATS + SCORE_FEATS
    Xr = ph[RF].values.astype(np.float32)

    def fit_rank(mask):
        idx = np.where(mask)[0]; order = np.argsort(grp[idx], kind="stable"); idx = idx[order]
        _, counts = np.unique(grp[idx], return_counts=True)
        return lgb.LGBMRanker(**rk).fit(Xr[idx], y[idx], group=counts)

    oof_r = np.zeros(len(ph))
    for f in FAMILIES:
        mk = (ph.behavior_family == f).values
        idx = np.where(mk)[0]
        for tr, va in GroupKFold(5).split(Xr[idx], y[idx], grp[idx]):
            # same 3-seed average as the deployed first stage, so the second stage is trained on the shortlist it will see
            acc = np.zeros(len(va))
            for sd in S1_SEEDS:
                rk["random_state"] = sd; rk["colsample_bytree"] = CS0   # same colsample for every seed, as in the experiments (ranker_ablate.cv)
                acc += fit_rank(np.isin(np.arange(len(ph)), idx[tr])).predict(Xr[idx[va]])
            rk["random_state"] = SEED; rk["colsample_bytree"] = CS0
            oof_r[idx[va]] = acc / len(S1_SEEDS)
    print(f"lambdarank family-specific: MAP@5={map5_from_scores(ph, oof_r, rel):.4f}")
    ph[["pair_id", "hand_id", "behavior_family", "y"]].assign(oof=oof, oof_f=oof_f, oof_rank=oof_r).to_parquet(WORK / "evidence_dev_oof.parquet")
    # ---- second stage on the first stage's shortlist
    ph["s1"] = oof_r
    ph["rk1"] = ph.groupby("pair_id").s1.rank(ascending=False, method="first")
    sub = ph[ph.rk1 <= STAGE2_K].copy()
    C, CF = consensus(sub)
    sub = pd.concat([sub, C], axis=1)
    RF2 = RF + CF
    rk2 = {**rk, "lambdarank_truncation_level": STAGE2_TRUNC, "extra_trees": os.environ.get("EV_S2_ET", "0") == "1"}
    X2 = sub[RF2].values.astype(np.float32); y2 = sub.y.values.astype(int); g2 = sub.pair_id.values
    oof2 = np.full(len(sub), np.nan)
    for f in FAMILIES:
        fm = (sub.behavior_family == f).values
        idx = np.where(fm)[0]
        for tr, va in GroupKFold(5).split(X2[idx], y2[idx], g2[idx]):
            tri = idx[tr]; tri = tri[np.argsort(g2[tri], kind="stable")]
            _, cnt = np.unique(g2[tri], return_counts=True)
            oof2[idx[va]] = np.mean([lgb.LGBMRanker(**{**rk2, "random_state": sd}).fit(X2[tri], y2[tri], group=cnt).predict(X2[idx[va]]) for sd in S2_SEEDS], axis=0)
    merged = ph.merge(sub[["pair_id", "hand_id"]].assign(s2=oof2), on=["pair_id", "hand_id"], how="left")
    comb = np.where(merged.s2.notna(), merged.s2.fillna(0), -1e9 + merged.s1)
    print(f"two-stage (shortlist {STAGE2_K} + pair-consensus features): MAP@5={map5_from_scores(ph, comb, rel):.4f}")
    rankers2 = {}
    for f in FAMILIES:
        fm = (sub.behavior_family == f).values
        tri = np.where(fm)[0]; tri = tri[np.argsort(g2[tri], kind="stable")]
        _, cnt = np.unique(g2[tri], return_counts=True)
        rankers2[f] = [lgb.LGBMRanker(**{**rk2, "random_state": sd}).fit(X2[tri], y2[tri], group=cnt) for sd in S2_SEEDS]
    pickle.dump({"models": rankers2, "feats": RF2, "K": STAGE2_K}, open(WORK / "evidence_rankers2.pkl", "wb"))

    rankers = {"all": [fit_rank(np.ones(len(ph), bool))]}
    for f in FAMILIES:
        rankers[f] = []
        for sd in S1_SEEDS:
            rk["random_state"] = sd; rk["colsample_bytree"] = CS0   # same colsample for every seed, as in the experiments (ranker_ablate.cv)
            rankers[f].append(fit_rank((ph.behavior_family == f).values))
        rk["random_state"] = SEED; rk["colsample_bytree"] = CS0
    pickle.dump({"models": rankers, "feats": RF}, open(WORK / "evidence_rankers.pkl", "wb"))
    # second stage-1 set with extra_trees (MAP@5 0.654 -> 0.674 alone); rank-blended 50/50 with the two-stage score at
    # inference: 0.6785 -> 0.6877 on the paired CV (2026-09-16). Kept separate so the stage-2 shortlist is unchanged.
    rk_et = {**rk, "extra_trees": True, "colsample_bytree": 0.5}
    rankers_et = {}
    for f in FAMILIES:
        rankers_et[f] = []
        for sd in S1_SEEDS:
            rk_et["random_state"] = sd
            idx = np.where((ph.behavior_family == f).values)[0]; idx = idx[np.argsort(grp[idx], kind="stable")]
            _, cnt = np.unique(grp[idx], return_counts=True)
            rankers_et[f].append(lgb.LGBMRanker(**rk_et).fit(Xr[idx], y[idx], group=cnt))
    pickle.dump({"models": rankers_et, "feats": RF}, open(WORK / "evidence_rankers_et.pkl", "wb"))
    ph[["pair_id", "hand_id", "behavior_family", "y"]].assign(oof=oof, oof_f=oof_f, oof_rank=oof_r).to_parquet(WORK / "evidence_dev_oof.parquet")
    print("done", time.time() - t)


if __name__ == "__main__":
    main()
