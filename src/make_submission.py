"""Fit final models on all development candidates, score evaluation pairs,
retrieve evidence hands and write a validated submission.csv."""
import sys, time, json, pickle, os
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from config import DATA, WORK, FAMILIES, N_JOBS, SEED
from train_pair import load_dev, PARAMS, ID_COLS, fit_pu
from evidence import load_pairhand, FEATS as HAND_FEATS


STAGE2_PARAMS = {**PARAMS, "num_leaves": int(os.environ.get("LGB_LEAVES", "15")), "n_estimators": int(os.environ.get("LGB_TREES", "1000")),
                 "extra_trees": os.environ.get("LGB_EXTRA", "0") == "1", "reg_lambda": float(os.environ.get("LGB_LAMBDA", PARAMS["reg_lambda"])),
                 "colsample_bytree": float(os.environ.get("LGB_COLSAMPLE", PARAMS["colsample_bytree"]))}   # extra_trees: dev AP_all +0.006, rank corr 0.80 with the base (2026-09-13)


SUSPECT_FILE, SUSPECT_THR = "dev_oof_v26.parquet", 0.3
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "42,7,2024,11,99").split(","))
CB_W = float(os.environ.get("CB_W", "0"))          # rank weight of the CatBoost ensemble (0 = LightGBM only)
USE_OVR = "--no-ovr" not in sys.argv   # the shipped configuration since v7; opt out explicitly
USE_OTHER = "--other" in sys.argv
TRANSDUCTIVE = "--transductive" in sys.argv   # add evaluation pairs as unlabelled negatives (weight 0.3)
SELF_TRAIN_TOP = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--selftrain=")), "0"))  # top-K eval pairs as pseudo-positives
FAMS = []   # families of rows appended by pu_targets (for OvR)
EV_W_GENERAL = float(os.environ.get("EV_W_GENERAL", "0"))   # weight of the general ranker in the evidence blend
EV_STAGE2 = os.environ.get("EV_STAGE2", "1") == "1"
EV_ET_W = float(os.environ.get("EV_ET_W", "0.5"))
# other_coordination rule: a pair the global model flags but every known-family OvR model rejects (ovr_max / risk_prob below
# OTHER_THR) is labelled other_coordination and ranked by the global model alone. Leave-one-family-out simulation: the ratio
# separates an unseen family from the known ones with AUC 0.996-1.000 (unknown_detect.py, 2026-09-16). 0 = off.
OTHER_THR = float(os.environ.get("OTHER_THR", "0"))
OTHER_MIN_RISK = float(os.environ.get("OTHER_MIN_RISK", "0.3"))    # rank-blend weight of the extra_trees stage-1 rankers (work/evidence_rankers_et.pkl)
BEH_THR = 0.01        # risk below which predicted_behavior stays "none"
EV_W_GRU = float(os.environ.get("EV_W_GRU", "0"))   # rank-blend weight of the GRU evidence model (work/seq_evidence_eval.parquet)
AUG_SUFFIXES = ["_sub1", "_sub2", "_sub3"]   # hand-subsampled copies of the development pairs (evaluation-like shared counts)


def pu_targets(d, unl_weight=0.3, pseudo_w=0.5):
    y = (d.grp == "pos").astype(int).values.copy()
    fam_pred = pd.read_parquet(WORK / SUSPECT_FILE)[["pid_a", "pid_b", "oof_family"]]
    fams = d[["pid_a", "pid_b", "behavior_family"]].merge(fam_pred, on=["pid_a", "pid_b"], how="left")
    FAMS.append(np.where(d.grp.values == "pos", fams.behavior_family.values, fams.oof_family.fillna("none").values))
    w = np.where(d.grp == "pos", 1.0, np.where(d.grp == "hardneg", 1.0, unl_weight)).astype(float)
    pos_weight = (w[y == 0].sum() / y.sum()) ** 0.5
    w = np.where(y == 1, pos_weight, w)
    oof = pd.read_parquet(WORK / SUSPECT_FILE)[["pid_a", "pid_b", "oof_risk"]]
    s = d[["pid_a", "pid_b"]].merge(oof, on=["pid_a", "pid_b"], how="left").oof_risk.fillna(0).values
    suspect = (d.grp == "unlabeled").values & (s > SUSPECT_THR)
    y[suspect] = 1; w[suspect] = pseudo_w * pos_weight
    return y, w, int(suspect.sum())


def fit_final(df, feats, seeds=SEEDS, aug_weight=0.5, ev_frame=None):
    Xs, Ys, Ws = [], [], []
    y, w, ns = pu_targets(df); print("stage-2: pseudo-positive suspects:", ns)
    Xs.append(df[feats].values.astype(np.float32)); Ys.append(y); Ws.append(w)
    meta = df[["pid_a", "pid_b", "grp", "behavior_family"]]
    for sfx in AUG_SUFFIXES:
        sub = pl.read_parquet(WORK / f"pairs_development{sfx}.parquet").to_pandas()
        sub = sub.merge(pl.read_parquet(WORK / f"handscore_development{sfx}.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if any(f.startswith("hpu_") for f in feats):
            sub = sub.merge(pl.read_parquet(WORK / f"handpu_development{sfx}.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if any(f.startswith("c10_") or f.startswith("c25_") for f in feats):
            sub = sub.merge(pl.read_parquet(WORK / f"cond_development{sfx}.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if any(f.startswith("hseq") for f in feats):
            sub = sub.merge(pl.read_parquet(WORK / f"handseq_development{sfx}.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if any(f.startswith("ct_") for f in feats):
            sub = sub.merge(pl.read_parquet(WORK / f"ct_development{sfx}.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        if any(f.startswith("meta_") for f in feats):   # session metadata does not depend on the hand subsample
            sub = sub.merge(pl.read_parquet(WORK / "meta_development.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        sub = meta.merge(sub, on=["pid_a", "pid_b"], how="inner")
        ys, ws, _ = pu_targets(sub)
        Xs.append(sub[feats].values.astype(np.float32)); Ys.append(ys); Ws.append(aug_weight * ws)
        print("augmentation", sfx, sub.shape)
    if TRANSDUCTIVE and ev_frame is not None:
        ye = np.zeros(len(ev_frame), dtype=int); we = np.full(len(ev_frame), 0.3)
        fam_e = np.array(["none"] * len(ev_frame), dtype=object)
        if SELF_TRAIN_TOP > 0 and "prior_risk" in ev_frame:
            top = np.argsort(-ev_frame.prior_risk.values)[:SELF_TRAIN_TOP]
            pos_weight = (Ws[0][Ys[0] == 1]).mean()
            ye[top] = 1; we[top] = 0.5 * pos_weight; fam_e[top] = ev_frame.prior_family.values[top]
        Xs.append(ev_frame[feats].values.astype(np.float32)); Ys.append(ye); Ws.append(we); FAMS.append(fam_e)
        print("transductive: eval rows added", len(ev_frame), "self-train positives", int(ye.sum()), flush=True)
    Xa = np.vstack(Xs); ya = np.concatenate(Ys); wa = np.concatenate(Ws)
    params = STAGE2_PARAMS
    models = [fit_pu(Xa, ya, wa, {**params, "random_state": s}) for s in seeds]
    if CB_W > 0:
        from catboost import CatBoostClassifier
        cb = [CatBoostClassifier(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=5, rsm=0.5,
                                 random_seed=s, thread_count=N_JOBS, verbose=0).fit(Xa, ya, sample_weight=wa)
              for s in seeds[:3]]
        models = models + cb
        print("ensemble: %d LightGBM + %d CatBoost (CatBoost rank weight %.2f)" % (len(seeds), len(cb), CB_W), flush=True)
    X = Xs[0]; pos_weight = None
    if USE_OVR:
        # one-vs-rest family risk models on the same augmented rows; other-family positives excluded
        fams_all = np.concatenate(FAMS)
        ovr = {}
        for f in FAMILIES:
            yf = ((ya == 1) & (fams_all == f)).astype(int)
            wf = wa.copy(); wf[(ya == 1) & (fams_all != f)] = 0.0
            pw = (wf[yf == 0].sum() / max(yf.sum(), 1)) ** 0.5
            wf = np.where(yf == 1, pw, wf)
            keep = wf > 0
            ovr[f] = [fit_pu(Xa[keep], yf[keep], wf[keep], {**params, "random_state": s}) for s in seeds[:3 if not TRANSDUCTIVE else 2]]
            print("ovr", f, int(yf.sum()), flush=True)
        models = (models, ovr)
    pos = df.grp == "pos"
    yfam = df.behavior_family[pos].map({f: i for i, f in enumerate(FAMILIES)}).astype(int).values
    fam = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=10, colsample_bytree=0.6,
                             n_jobs=N_JOBS, verbose=-1, random_state=SEED).fit(X[pos.values], yfam)
    return models, fam


def blend(models, X):
    """Returns (score, probability). The score mixes the CatBoost members in by rank; the
    probability is the plain LightGBM mean and is what the behaviour threshold must use,
    because a rank is uniform on [0,1] and would let BEH_THR through for nearly every pair."""
    n_cb = 3 if CB_W > 0 else 0
    lgbm = models[:len(models) - n_cb] if n_cb else models
    p = np.mean([m.predict_proba(X)[:, 1] for m in lgbm], axis=0)
    if not n_cb:
        return p, p
    q = np.mean([m.predict_proba(X)[:, 1] for m in models[-n_cb:]], axis=0)
    rn = lambda v: pd.Series(v).rank(pct=True).values
    return (1 - CB_W) * rn(p) + CB_W * rn(q), p


def main(out="submission.csv", do_evidence=True):
    t = time.time()
    df = load_dev()
    feats = json.load(open(WORK / "feats.json"))
    if os.environ.get("FEAT_FILE"):     # restricted feature list (nested-CV feature selection, 2026-09-17)
        feats = [f for f in json.load(open(WORK / os.environ["FEAT_FILE"])) if f in feats]
        print("restricted feature list:", os.environ["FEAT_FILE"], len(feats), flush=True)
    ev = pl.read_parquet(WORK / "pairs_evaluation.parquet").to_pandas()
    pm = pl.read_parquet(WORK / "players_map.parquet").to_pandas().set_index("player_id").pid
    ep = pd.read_csv(DATA / "evaluation_pairs.csv")
    ep["pid_a"] = ep.player_1.map(pm).astype(int); ep["pid_b"] = ep.player_2.map(pm).astype(int)
    ev = ep.merge(ev, on=["pid_a", "pid_b"], how="left")
    hs = pl.read_parquet(WORK / "handscore_evaluation.parquet").to_pandas()
    ev = ev.merge(hs, on=["pid_a", "pid_b"], how="left")
    if (WORK / "handpu_evaluation.parquet").exists() and any(f.startswith("hpu_") for f in feats):
        ev = ev.merge(pl.read_parquet(WORK / "handpu_evaluation.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
    if any(f.startswith("c10_") or f.startswith("c25_") for f in feats):
        ev = ev.merge(pl.read_parquet(WORK / "cond_evaluation.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
    if any(f.startswith("hseq") for f in feats):
        ev = ev.merge(pl.read_parquet(WORK / "handseq_evaluation.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
    if any(f.startswith("ct_") for f in feats):
        ev = ev.merge(pl.read_parquet(WORK / "ct_evaluation.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        cc = [f for f in feats if f.startswith("ct_")]; print("collusion-table features on eval: null rate", float(ev[cc].isna().any(axis=1).mean()), flush=True)
    if any(f.startswith("meta_") for f in feats):
        ev = ev.merge(pl.read_parquet(WORK / "meta_evaluation.parquet").to_pandas(), on=["pid_a", "pid_b"], how="left")
        mc = [f for f in feats if f.startswith("meta_")]
        assert ev[mc].notna().all().all(), "session metadata missing for some evaluation pairs"
    if TRANSDUCTIVE and SELF_TRAIN_TOP > 0:
        prior = pd.read_parquet(WORK / "eval_scores.parquet")[["pair_id", "risk_score", "predicted_behavior"]].rename(
            columns={"risk_score": "prior_risk", "predicted_behavior": "prior_family"})
        ev = ev.merge(prior, on="pair_id", how="left")
    assert ev.shared.notna().all() and (ev.shared == ev.shared_hands).all(), "candidate table does not cover evaluation pairs"
    X = ev[feats].values.astype(np.float32)
    if TRANSDUCTIVE:
        # cross-fitting: eval fold k is scored by models that saw only the other eval folds as unlabelled negatives
        rng = np.random.RandomState(SEED); efold = rng.randint(0, 5, len(ev))
        risk_prob = np.zeros(len(ev)); risk_lgb = np.zeros(len(ev)); ovr_max = np.zeros(len(ev)); fam_p = np.zeros((len(ev), 3))
        for k in range(5):
            FAMS.clear()
            tr_ev = ev[efold != k]
            models_k, fam_model_k = fit_final(df, feats, seeds=(42, 7, 2024), ev_frame=tr_ev)
            if USE_OVR:
                models_k, ovr_k = models_k
            te = efold == k
            risk_prob[te], risk_lgb[te] = blend(models_k, X[te])
            fam_p[te] = fam_model_k.predict_proba(X[te])
            if USE_OVR:
                ovr_max[te] = np.max([np.mean([m.predict_proba(X[te])[:, 1] for m in ovr_k[f]], axis=0) for f in FAMILIES], axis=0)
            print(f"transductive fold {k} done {time.time()-t:.0f}s", flush=True)
    else:
        models, fam_model = fit_final(df, feats)
        if USE_OVR:
            models, ovr = models
        risk_prob, risk_lgb = blend(models, X)
        fam_p = fam_model.predict_proba(X)
        if USE_OVR:
            ovr_max = np.max([np.mean([m.predict_proba(X)[:, 1] for m in ovr[f]], axis=0) for f in FAMILIES], axis=0)
    risk = risk_prob
    fam = np.array(FAMILIES)[fam_p.argmax(1)]
    if USE_OVR:
        ev["risk_prob"] = risk_prob; ev["ovr_max"] = ovr_max
        ev["ovr_ratio"] = ovr_max / (risk_prob + 1e-6)
    for i, f in enumerate(FAMILIES):
        ev["p_" + f] = fam_p[:, i]
    if USE_OVR:
        risk = 0.5 * pd.Series(risk_prob).rank(pct=True).values + 0.5 * pd.Series(ovr_max).rank(pct=True).values
        risk = risk / risk.max()
        print("ovr blend: corr(global, ovr)=%.3f" % np.corrcoef(risk_prob, ovr_max)[0, 1], flush=True)
    # BEH_THR is applied to the LightGBM probability, never to the blended rank (a rank is uniform,
    # so any small threshold would assign a family to nearly every pair).
    ev["risk_score"] = risk; ev["predicted_behavior"] = np.where(risk_lgb >= BEH_THR, fam, "none")
    if OTHER_THR > 0 and USE_OVR:
        other = (ev.ovr_ratio.values < OTHER_THR) & (risk_prob >= OTHER_MIN_RISK)
        ev.loc[other, "predicted_behavior"] = "other_coordination"
        # the OvR blend drags an unknown family down; rank these pairs by the global model alone (same rank scale)
        gr = pd.Series(risk_prob).rank(pct=True).values
        ev.loc[other, "risk_score"] = gr[other]; risk = ev.risk_score.values
        print(f"other_coordination rule: ratio<{OTHER_THR}, risk_prob>={OTHER_MIN_RISK} -> {int(other.sum())} pairs; "
              f"ratio quantiles among risk_prob>=0.3: {np.quantile(ev.ovr_ratio.values[risk_prob >= 0.3], [0.05, 0.25, 0.5]).round(3)}", flush=True)
    if USE_OTHER:
        from other_coord import flag_other
        ev["risk_score"] = risk
        mask, div, _ = flag_other(ev, ev, q=0.995, pmax_thr=0.9, risk_thr=0.3)
        floor = np.sort(risk)[::-1][1500]
        ev.loc[mask, "predicted_behavior"] = "other_coordination"
        ev.loc[mask, "risk_score"] = np.maximum(ev.loc[mask, "risk_score"].values, floor)
        risk = ev.risk_score.values
        print("other_coordination assigned:", int(mask.sum()), "floor=%.4f" % floor, flush=True)
    print("eval risk quantiles", np.quantile(risk, [0.5, 0.9, 0.99, 0.999]).round(4), "n>0.5:", int((risk > 0.5).sum()),
          f"{time.time()-t:.0f}s", flush=True)
    print(ev.predicted_behavior.value_counts().to_dict())
    sub = pd.read_csv(DATA / "sample_submission.csv")[["pair_id"]]
    sub = sub.merge(ev[["pair_id", "risk_score", "predicted_behavior"]], on="pair_id", how="left")
    cols = [f"evidence_hand_{i}" for i in range(1, 6)]
    for c in cols:
        sub[c] = "NO_EVIDENCE"
    if do_evidence:
        rk = pickle.load(open(WORK / "evidence_rankers.pkl", "rb")); emodels, RF = rk["models"], rk["feats"]
        # the 12M evaluation pair-hands do not fit in memory under the 20 GB WSL cap: process table chunks (pairs never span tables)
        tops = []
        for lo in range(0, 400, 50):
            ph = load_pairhand("evaluation", ev, lo, lo + 50).to_pandas()
            ph = ph.merge(ev[["pid_a", "pid_b", "pair_id", "predicted_behavior"]], on=["pid_a", "pid_b"])
            for fn in ["handpu_eval_hands.parquet", "handseq_eval_hands.parquet", "seq_evidence_eval.parquet"]:
                if (WORK / fn).exists():
                    ex = pl.read_parquet(WORK / fn).to_pandas()
                    ph = ph.merge(ex, on=["pid_a", "pid_b", "hand_id"], how="left")
            sc = [c for c in RF if c.startswith("s_")]
            if sc:
                print("evidence: extra score feats", sc, "null rate", float(ph[sc].isna().any(axis=1).mean()), flush=True)
                ph[sc] = ph[sc].fillna(0.0)
            Xh = ph[RF].values.astype(np.float32)
            pred = lambda ms, Xm: np.mean([m.predict(Xm) for m in (ms if isinstance(ms, list) else [ms])], axis=0)
            s_all = pred(emodels["all"], Xh)
            s_fam = np.zeros(len(ph))
            for f in FAMILIES:
                mk = (ph.predicted_behavior == f).values
                if mk.any():
                    s_fam[mk] = pred(emodels[f], Xh[mk])
            none_mk = ~ph.predicted_behavior.isin(FAMILIES).values
            s_fam[none_mk] = s_all[none_mk]
            # rank-normalise within pair before blending (ranker outputs are not probabilities)
            g = ph.pair_id.values
            rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
            ph["s"] = EV_W_GENERAL * rn(s_all) + (1 - EV_W_GENERAL) * rn(s_fam)
            if EV_W_GRU > 0 and (WORK / "seq_evidence_eval.parquet").exists():
                if "s_gru" not in ph:
                    ph = ph.merge(pd.read_parquet(WORK / "seq_evidence_eval.parquet"), on=["pid_a", "pid_b", "hand_id"], how="left")
                assert ph.s_gru.notna().all(), "GRU evidence scores missing for some pair-hands"
                g = ph.pair_id.values
                ph["s"] = (1 - EV_W_GRU) * rn(ph["s"].values) + EV_W_GRU * rn(ph.s_gru.values)
                print("evidence: blended GRU scores with weight", EV_W_GRU, flush=True)
            if (WORK / "evidence_rankers2.pkl").exists() and EV_STAGE2:
                from evidence import consensus
                r2 = pickle.load(open(WORK / "evidence_rankers2.pkl", "rb"))
                ph["rk1"] = ph.groupby("pair_id")["s"].rank(ascending=False, method="first")
                sl = ph[ph.rk1 <= r2["K"]].copy()
                C, _ = consensus(sl)
                sl = pd.concat([sl, C], axis=1)
                X2 = sl[r2["feats"]].values.astype(np.float32)
                s2 = np.zeros(len(sl))
                for f in FAMILIES:
                    mk = (sl.predicted_behavior == f).values
                    if mk.any():
                        s2[mk] = pred(r2["models"][f], X2[mk])
                other = ~sl.predicted_behavior.isin(FAMILIES).values
                if other.any():
                    s2[other] = np.mean([pred(r2["models"][f], X2[other]) for f in FAMILIES], axis=0)
                sl["s2"] = s2
                ph = ph.merge(sl[["pid_a", "pid_b", "hand_id", "s2"]], on=["pid_a", "pid_b", "hand_id"], how="left")
                ph["s"] = np.where(ph.s2.notna(), ph.s2.fillna(0), -1e9 + ph["s"])
                print("evidence: second-stage re-ranking applied to the top", r2["K"], flush=True)
            if (WORK / "evidence_rankers_et.pkl").exists() and EV_ET_W > 0:
                ret = pickle.load(open(WORK / "evidence_rankers_et.pkl", "rb"))
                Xe = ph[ret["feats"]].values.astype(np.float32)
                s_et = np.zeros(len(ph))
                for f in FAMILIES:
                    mk = (ph.predicted_behavior == f).values
                    if mk.any():
                        s_et[mk] = pred(ret["models"][f], Xe[mk])
                none_mk = ~ph.predicted_behavior.isin(FAMILIES).values
                if none_mk.any():
                    s_et[none_mk] = np.mean([pred(ret["models"][f], Xe[none_mk]) for f in FAMILIES], axis=0)
                g = ph.pair_id.values
                rn = lambda v: pd.Series(v).groupby(g).rank(pct=True).values
                ph["s"] = (1 - EV_ET_W) * rn(ph["s"].values) + EV_ET_W * rn(s_et)
                print("evidence: blended extra_trees stage-1 rankers with weight", EV_ET_W, flush=True)
            top = ph.sort_values(["pair_id", "s", "started_at"], ascending=[True, False, True]).groupby("pair_id").head(5)
            tops.append(top)
            print(f"evidence chunk {lo}-{lo+50}: {len(ph)} pair-hands  {time.time()-t:.0f}s", flush=True)
            del ph, Xh
        top = pd.concat(tops, ignore_index=True)
        top["rank"] = top.groupby("pair_id").cumcount() + 1
        wide = top.pivot(index="pair_id", columns="rank", values="hand_id")
        wide.columns = [f"evidence_hand_{i}" for i in wide.columns]
        sub = sub.drop(columns=cols).merge(wide.reset_index(), on="pair_id", how="left")
        for c in cols:
            if c not in sub:
                sub[c] = "NO_EVIDENCE"
            sub[c] = sub[c].fillna("NO_EVIDENCE")
        print("evidence rows", len(top), f"{time.time()-t:.0f}s", flush=True)
    sub = sub[["pair_id", "risk_score", "predicted_behavior"] + cols]
    validate(sub, ep)
    sub.to_csv(WORK / out, index=False)
    extra_cols = [c for c in ("risk_prob", "ovr_max", "ovr_ratio") if c in ev.columns]
    ev[["pair_id", "pid_a", "pid_b", "shared", "risk_score", "predicted_behavior"] + ["p_" + f for f in FAMILIES] + extra_cols].to_parquet(WORK / "eval_scores.parquet")
    print("wrote", WORK / out, sub.shape, f"{time.time()-t:.0f}s")


def validate(sub, ep):
    hands = pd.read_parquet(DATA / "hands.parquet", columns=["hand_id", "phase"])
    eval_hands = set(hands.hand_id[hands.phase == "evaluation"])
    assert list(sub.columns) == ["pair_id", "risk_score", "predicted_behavior"] + [f"evidence_hand_{i}" for i in range(1, 6)]
    assert len(sub) == len(ep) and sub.pair_id.is_unique and set(sub.pair_id) == set(ep.pair_id)
    assert sub.risk_score.between(0, 1).all() and not sub.isna().any().any()
    assert set(sub.predicted_behavior) <= {"none", *FAMILIES, "other_coordination"}
    cols = [f"evidence_hand_{i}" for i in range(1, 6)]
    for row in sub[cols].itertuples(index=False, name=None):
        hs = [h for h in row if h != "NO_EVIDENCE"]
        assert len(hs) == len(set(hs)) and set(hs) <= eval_hands
    print("submission checks passed")


if __name__ == "__main__":
    main(do_evidence="--no-evidence" not in sys.argv)
