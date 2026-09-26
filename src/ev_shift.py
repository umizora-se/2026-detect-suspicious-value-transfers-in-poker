"""Evidence ranker under evaluation-like session lengths: evaluate on hand-subsampled copies of the positive pairs (relevant
hands restricted to the kept ones; pos_frac and consensus recomputed on the reduced set). Then train with subsampled copies."""
import os, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from config import WORK, DATA, FAMILIES, SEED
from ranker_ablate import load, BASE
from evidence import map5_from_scores, consensus, CONS_PROPS, STAGE2_K, STAGE2_TRUNC
ph, rel, F, RELF = load()
S3 = (SEED, 7, 2024); ET = {**BASE, "extra_trees": True, "colsample_bytree": 0.5}
def subsample(df, frac, seed):
    rng = np.random.RandomState(seed); keep = rng.rand(len(df)) < frac
    d = df[keep].copy().sort_values(["pair_id", "started_at"]); d["pos_frac"] = d.groupby("pair_id").cumcount() / d.groupby("pair_id").hand_id.transform("size")
    return d.reset_index(drop=True)
def rel_of(d): return {p: set(g.hand_id[g.y == 1]) for p, g in d.groupby("pair_id")}
def fit_rankers(tr_df, params, seeds):
    models = {}
    for f in FAMILIES:
        d = tr_df[tr_df.behavior_family == f].sort_values("pair_id"); _, cnt = np.unique(d.pair_id.values, return_counts=True)
        models[f] = [lgb.LGBMRanker(**{**params, "random_state": sd}).fit(d[F].values.astype(np.float32), d.y.values.astype(int), group=cnt) for sd in seeds]
    return models
def score(models, d):
    s = np.zeros(len(d))
    for f in FAMILIES:
        m = (d.behavior_family == f).values
        if m.any(): s[m] = np.mean([mm.predict(d[F].values.astype(np.float32)[m]) for mm in models[f]], axis=0)
    return s
def stage2_fit_apply(tr_df, s1_tr, te_df, s1_te, seeds=(SEED,)):
    def shortlist(d, s1):
        d = d.copy(); d["s1"] = s1; d["rk1"] = d.groupby("pair_id").s1.rank(ascending=False, method="first"); sl = d[d.rk1 <= STAGE2_K].copy()
        C, CF = consensus(sl); return pd.concat([sl, C], axis=1), CF
    sl_tr, CF = shortlist(tr_df, s1_tr); sl_te, _ = shortlist(te_df, s1_te); feats2 = list(F) + CF
    out = np.full(len(te_df), np.nan); rk2 = {**BASE, "lambdarank_truncation_level": STAGE2_TRUNC}
    te_idx = te_df.reset_index(drop=True); pos = pd.Series(np.arange(len(te_idx)), index=pd.MultiIndex.from_arrays([te_idx.pair_id, te_idx.hand_id]))
    for f in FAMILIES:
        a = sl_tr[sl_tr.behavior_family == f].sort_values("pair_id"); b = sl_te[sl_te.behavior_family == f]
        if len(b) == 0: continue
        _, cnt = np.unique(a.pair_id.values, return_counts=True)
        p = np.mean([lgb.LGBMRanker(**{**rk2, "random_state": sd}).fit(a[feats2].values.astype(np.float32), a.y.values.astype(int), group=cnt).predict(b[feats2].values.astype(np.float32)) for sd in seeds], axis=0)
        out[pos.loc[list(zip(b.pair_id, b.hand_id))].values] = p
    return np.where(np.isnan(out), -1e9 + s1_te, out)
pairs = ph.pair_id.unique(); gk = GroupKFold(5)
subs = {frac: subsample(ph, frac, 1) for frac in (0.66, 0.5)}
rows = []
for name, train_mode in (("train: full", "full"), ("train: full + sub0.66 + sub0.5 copies", "aug")):
    res = {}
    for te_name, te_full in [("full", ph)] + [(f"sub{fr}", subs[fr]) for fr in subs]:
        oof_two = np.zeros(len(te_full)); oof_et = np.zeros(len(te_full))
        for tr_p, va_p in gk.split(pairs, groups=pairs):
            trp, vap = set(pairs[tr_p]), set(pairs[va_p])
            tr_df = ph[ph.pair_id.isin(trp)]
            if train_mode == "aug": tr_df = pd.concat([tr_df] + [s[s.pair_id.isin(trp)] for s in subs.values()], ignore_index=True)
            # duplicate pair ids across copies must be distinct groups
            if train_mode == "aug": tr_df = tr_df.assign(pair_id=tr_df.pair_id + np.repeat(["", "#a", "#b"], [int((ph.pair_id.isin(trp)).sum())] + [int(s.pair_id.isin(trp).sum()) for s in subs.values()]))
            te = te_full[te_full.pair_id.isin(vap)]; te_mask = te_full.pair_id.isin(vap).values
            mb = fit_rankers(tr_df, BASE, S3); me = fit_rankers(tr_df, ET, S3)
            s1_tr = score(mb, tr_df); s1_te = score(mb, te); et_te = score(me, te)
            two = stage2_fit_apply(tr_df, s1_tr, te, s1_te)
            oof_two[te_mask] = two; oof_et[te_mask] = et_te
        g = te_full.pair_id.values; rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
        r = rel_of(te_full); res[te_name] = round(map5_from_scores(te_full, 0.5 * rn(oof_two) + 0.5 * rn(oof_et), r), 4)
    print(f"{name:42s} MAP@5 blend on test sets: {res}", flush=True)
