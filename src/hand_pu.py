"""Hand-level PU model: hands of positive pairs vs hands of non-positive pairs.

Unlike the evidence rankers (planted evidence vs other hands *within* positive
pairs), this model learns what a colluding pair's hands look like compared to
ordinary pairs, so it can also score manipulated hands that were not planted
as evidence. Per-pair aggregates of its scores (max, top-k means, counts) are
added as pair features (work/handpu_{phase}{suffix}.parquet).

Leakage control: pairs used for training (positives, confirmed non-targets and
a random sample of unlabelled pairs) get out-of-fold scores (GroupKFold by
pair); every other pair is scored by the model fitted on all training pairs.
"""
import glob, time, pickle, os, sys
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from evidence import hand_features, FEATS
from features import subsample, FRAC, SUFFIX

PARAMS = dict(n_estimators=int(os.environ.get("HPU_TREES", "600")), learning_rate=0.03, num_leaves=int(os.environ.get("HPU_LEAVES", "31")),
              min_child_samples=100, subsample=0.7, subsample_freq=1, extra_trees=os.environ.get("HPU_EXTRA", "0") == "1",
              colsample_bytree=0.6, reg_lambda=10.0, n_jobs=N_JOBS, verbose=-1, random_state=int(os.environ.get("HPU_SEED", SEED)))
N_UNL_PAIRS = int(os.environ.get("HPU_UNL", "4000"))
PSEUDO_THR = float(os.environ.get("HPU_PSEUDO", "0"))   # pair-level OOF threshold for pseudo-positive pairs (0 = off)
PSEUDO_W = 0.5
ITER_TOP = float(os.environ.get("HPU_ITER", "0"))   # >0: 2nd round keeps only evidence + top-fraction OOF hands of each positive pair as positives
EV_WEIGHT = float(os.environ.get("HPU_EVW", "3.0"))
FAMILY_MODELS = os.environ.get("HPU_FAMILY", "1") == "1"   # planted evidence hands count more than the other hands of a positive pair


USE_SEQ = os.environ.get("HPU_SEQ", "0") == "1"
SEQ_COLS = ["s_seq", "s_seq_coor", "s_seq_dire", "s_seq_soft"]
USE_PIP = os.environ.get("HPU_PIP", "0") == "1"    # partner-informed policy llr per hand (policy_pair.py --hand)
PIP_COLS = ["ph_" + c + s for c in ("llr", "llr_al", "llr_max", "rd_a", "rd_f", "beat_rf", "beat_ra") for s in ("_ab", "_ba", "")]
XFEATS = FEATS + (SEQ_COLS if USE_SEQ else []) + (PIP_COLS if USE_PIP else [])


def scan_phase(phase, tid_lo=None, tid_hi=None):
    lf = pl.scan_parquet(sorted(glob.glob(str(WORK / "pairhand" / "part_*.parquet")))).filter(pl.col("phase") == phase)
    if tid_lo is not None:
        lf = lf.filter((pl.col("tid") >= tid_lo) & (pl.col("tid") < tid_hi))
    lf = hand_features(subsample(lf))
    key = ["pid_a", "pid_b"]
    lf = lf.sort(key + ["started_at"]).with_columns(pos_frac=(pl.int_range(pl.len()).over(key) / pl.len().over(key)).cast(pl.Float32))
    if USE_SEQ:
        fn = "handseq_dev_hands.parquet" if phase == "development" else "handseq_eval_hands.parquet"
        sq = pl.scan_parquet(WORK / fn).select(["pid_a", "pid_b", "hand_id"] + SEQ_COLS).with_columns(pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
        lf = lf.join(sq, on=["pid_a", "pid_b", "hand_id"], how="left").with_columns([pl.col(c).fill_null(0.0) for c in SEQ_COLS])
    if USE_PIP:
        pp = pl.scan_parquet(WORK / "pip_hand.parquet").select(["pid_a", "pid_b", "hand_id"] + PIP_COLS)
        lf = lf.join(pp, on=["pid_a", "pid_b", "hand_id"], how="left").with_columns([pl.col(c).fill_null(0.0) for c in PIP_COLS])
    return lf.select(key + ["hand_id"] + XFEATS)


HPU_SEEDS = [int(x) for x in os.environ.get("HPU_SEEDS", str(PARAMS["random_state"])).split(",")]


class Bag:
    """Average of LightGBM classifiers that differ only in random_state (hand-PU seed noise moves the
    pair model's quick AP_all by +-0.005; averaging the hand scores removes most of it)."""
    def __init__(self, params, seeds):
        self.models = [lgb.LGBMClassifier(**{**params, "random_state": sd}) for sd in seeds]

    def fit(self, X, y, sample_weight=None):
        for m in self.models:
            m.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def make_model():
    return Bag(PARAMS, HPU_SEEDS) if len(HPU_SEEDS) > 1 else lgb.LGBMClassifier(**PARAMS)


def design(df: pl.DataFrame):
    """Column-by-column fill; a 18M-row frame plus a second full copy does not fit in memory."""
    X = np.empty((df.height, len(XFEATS)), dtype=np.float32)
    for i, c in enumerate(XFEATS):
        X[:, i] = df[c].to_numpy()
    return X


def score_stream(phase, models, oof_lookup=None, chunk=50):
    """Score every (pair, hand) of a phase in table-sized chunks and return the per-pair aggregates."""
    parts = []
    for lo in range(0, 400, chunk):
        d = scan_phase(phase, lo, lo + chunk).collect()
        if d.height == 0:
            continue
        X = design(d)
        d = d.select("pid_a", "pid_b", "hand_id")
        cols = {"s_pu": models["all"].predict_proba(X)[:, 1].astype(np.float32)}
        for f in FAMILIES:
            if f in models:
                cols["s_pu_" + f[:4]] = models[f].predict_proba(X)[:, 1].astype(np.float32)
        del X
        d = d.with_columns([pl.Series(k, v) for k, v in cols.items()])
        if oof_lookup is not None:
            d = (d.join(oof_lookup, on=["pid_a", "pid_b", "hand_id"], how="left")
                 .with_columns([pl.coalesce([pl.col(k + "_oof"), pl.col(k)]).alias(k) for k in cols])
                 .drop([k + "_oof" for k in cols]))
        out = aggregate(d)
        for k in cols:
            if k != "s_pu":
                out = out.join(aggregate(d, k, "hpu_" + k[5:]), on=["pid_a", "pid_b"])
        parts.append(out)
        del d
    return pl.concat(parts)


def aggregate(df: pl.DataFrame, col="s_pu", prefix="hpu") -> pl.DataFrame:
    c = pl.col(col)
    return df.group_by("pid_a", "pid_b").agg([
        c.max().alias(f"{prefix}_max"), c.top_k(3).mean().alias(f"{prefix}_top3"), c.top_k(5).mean().alias(f"{prefix}_top5"),
        c.top_k(10).mean().alias(f"{prefix}_top10"), c.mean().alias(f"{prefix}_mean"), c.std().alias(f"{prefix}_std"),
        (c > 0.5).mean().alias(f"{prefix}_r50"), (c > 0.8).mean().alias(f"{prefix}_r80"), (c > 0.8).sum().alias(f"{prefix}_n80"),
        c.quantile(0.9).alias(f"{prefix}_q90"),
    ]).sort("pid_a", "pid_b")


def main():
    t = time.time()
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    lab = pd.read_csv(DATA / "development_labels.csv")
    lab["pid_a"] = lab.player_1.map(pm).astype(int); lab["pid_b"] = lab.player_2.map(pm).astype(int)
    ev = pd.read_csv(DATA / "development_evidence.csv")
    ev_keys = set(zip(ev.pair_id, ev.hand_id))
    # polars unique() does not preserve row order, so the negative sample drawn below would
    # differ on every run and the whole pipeline would be irreproducible.
    pairs = scan_phase("development").select("pid_a", "pid_b").unique().sort(["pid_a", "pid_b"]).collect().to_pandas()
    print("dev pairs", len(pairs), f"{time.time()-t:.0f}s", flush=True)
    labelled = lab[["pid_a", "pid_b", "pair_id", "label"]]
    pairs = pairs.merge(labelled, on=["pid_a", "pid_b"], how="left")
    rng = np.random.RandomState(SEED)
    unl = pairs[pairs.label.isna()]
    pseudo = None
    if PSEUDO_THR > 0:
        oo = pd.read_parquet(WORK / "dev_oof_v26.parquet")[["pid_a", "pid_b", "grp", "oof_risk", "oof_family"]]
        oo = oo[(oo.grp == "unlabeled") & (oo.oof_risk > PSEUDO_THR)]
        pseudo = unl.merge(oo[["pid_a", "pid_b", "oof_family"]], on=["pid_a", "pid_b"]).assign(label=1.0)
        pseudo["pair_id"] = ["PSEUDO_%d" % i for i in range(len(pseudo))]
        unl = unl[~unl.set_index(["pid_a", "pid_b"]).index.isin(pseudo.set_index(["pid_a", "pid_b"]).index)]
        print("pseudo-positive pairs (unlabelled, pair OOF > %.2f):" % PSEUDO_THR, len(pseudo), flush=True)
    unl_sample = unl.sample(min(N_UNL_PAIRS, len(unl)), random_state=rng)
    train_pairs = pd.concat([pairs[pairs.label.notna()], unl_sample.assign(label=0.0)]
                            + ([pseudo.drop(columns=["oof_family"])] if pseudo is not None else []))
    train_pairs["grp"] = np.arange(len(train_pairs))
    keys = pl.DataFrame(train_pairs[["pid_a", "pid_b", "label", "grp", "pair_id"]]).with_columns(
        pl.col("pid_a").cast(pl.UInt32), pl.col("pid_b").cast(pl.UInt32))
    # only the training pairs' hands are materialised, and even that is read table-by-table:
    # scan_phase sorts within the phase, and sorting all 18M rows at once exhausts memory.
    tr = pl.concat([scan_phase("development", lo, lo + 50).join(keys.lazy(), on=["pid_a", "pid_b"], how="inner").collect()
                    for lo in range(0, 400, 50)])
    X = design(tr)
    tr = tr.select("pid_a", "pid_b", "hand_id", "label", "grp", "pair_id")
    y = tr["label"].to_numpy().astype(int); grp = tr["grp"].to_numpy()
    is_ev = np.array([(p, h) in ev_keys for p, h in zip(tr["pair_id"].to_list(), tr["hand_id"].to_list())])
    is_pseudo = tr["pair_id"].to_pandas().str.startswith("PSEUDO").values
    w = np.where(y == 1, np.where(is_ev, EV_WEIGHT, np.where(is_pseudo, PSEUDO_W, 1.0)), 1.0)
    w = np.where(y == 1, w * (w[y == 0].sum() / w[y == 1].sum()) ** 0.5, w)
    print("train hands", len(y), "pos hands", int(y.sum()), "train pairs", len(train_pairs), f"{time.time()-t:.0f}s", flush=True)
    oof = np.zeros(len(y))
    for k, (a, b) in enumerate(GroupKFold(5).split(X, y, grp)):
        m = make_model().fit(X[a], y[a], sample_weight=w[a]); oof[b] = m.predict_proba(X[b])[:, 1]
    print(f"hand PU OOF AUC={roc_auc_score(y, oof):.4f}; evidence hands mean score={oof[is_ev].mean():.3f}, "
          f"other positive-pair hands={oof[(y==1)&~is_ev].mean():.3f}, negative hands={oof[y==0].mean():.3f}", flush=True)
    full = make_model().fit(X, y, sample_weight=w)
    models = {"all": full}
    oof_cols = {"s_pu": oof.astype(np.float32)}
    if FAMILY_MODELS:
        fam_of_pair = lab.set_index("pair_id").behavior_family
        if pseudo is not None:
            fam_of_pair = pd.concat([fam_of_pair, pseudo.set_index("pair_id").oof_family])
        fam_rows = tr["pair_id"].to_pandas().map(fam_of_pair).fillna("none").values
        for f in FAMILIES:
            yf = ((y == 1) & (fam_rows == f)).astype(int)
            keep = ~((y == 1) & (fam_rows != f))          # drop other-family positives
            wf = np.where(yf == 1, np.where(is_ev, EV_WEIGHT, 1.0), 1.0).astype(float)
            wf = np.where(yf == 1, wf * (wf[(yf == 0) & keep].sum() / max(wf[yf == 1].sum(), 1)) ** 0.5, wf)
            oof_f = np.zeros(len(y))
            for a, b in GroupKFold(5).split(X, yf, grp):
                a = a[keep[a]]
                m = make_model().fit(X[a], yf[a], sample_weight=wf[a]); oof_f[b] = m.predict_proba(X[b])[:, 1]
            print(f"  family model {f}: OOF AUC={roc_auc_score(yf[keep], oof_f[keep]):.4f} {time.time()-t:.0f}s", flush=True)
            models[f] = make_model().fit(X[keep], yf[keep], sample_weight=wf[keep])
            oof_cols["s_pu_" + f[:4]] = oof_f.astype(np.float32)
    del X
    pickle.dump(models, open(WORK / "hand_pu_model.pkl", "wb"))
    oo = tr.select("pid_a", "pid_b", "hand_id", "pair_id").with_columns([pl.Series(k, v) for k, v in oof_cols.items()])
    if FRAC >= 1.0:
        oo.write_parquet(WORK / "handpu_train_oof.parquet")
    lookup = oo.select(["pid_a", "pid_b", "hand_id"] + [pl.col(k).alias(k + "_oof") for k in oof_cols])
    score_stream("development", models, lookup).write_parquet(WORK / f"handpu_development{SUFFIX}.parquet")
    print("development aggregated", f"{time.time()-t:.0f}s", flush=True)
    if FRAC < 1.0:
        print("done (subsample)", f"{time.time()-t:.0f}s"); return
    score_stream("evaluation", models).write_parquet(WORK / "handpu_evaluation.parquet")
    print("done", f"{time.time()-t:.0f}s")


def score_eval():
    """Per-hand scores of every evaluation (pair, hand) with the saved models -> work/handpu_eval_hands.parquet.
    Scored in table-sized chunks: the 12M evaluation rows do not fit in memory at once, and pairs never span
    tables, so pos_frac and the per-pair ordering are identical to a single-pass computation."""
    t = time.time()
    models = pickle.load(open(WORK / "hand_pu_model.pkl", "rb"))
    key = ["pid_a", "pid_b"]; parts = []
    for lo in range(0, 400, 50):
        d = scan_phase("evaluation", lo, lo + 50).collect()
        if d.height == 0:
            continue
        X = design(d)
        cols = {"s_pu": models["all"].predict_proba(X)[:, 1].astype(np.float32)}
        for f in FAMILIES:
            cols["s_pu_" + f[:4]] = models[f].predict_proba(X)[:, 1].astype(np.float32)
        del X
        parts.append(d.select(key + ["hand_id"]).with_columns([pl.Series(k, v) for k, v in cols.items()]))
        del d
        print(f"  eval chunk {lo}-{lo + 50}: {parts[-1].height} rows {time.time()-t:.0f}s", flush=True)
    evl = pl.concat(parts)
    evl.write_parquet(WORK / "handpu_eval_hands.parquet")
    print("eval hands scored", evl.height, f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    if "--score-eval" in sys.argv:
        score_eval()
    else:
        main()
