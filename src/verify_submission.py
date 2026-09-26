"""Strict check of a submission file against the competition's Submission spec.
usage: python3 verify_submission.py work/submission_vNN.csv [...]"""
import sys, numpy as np, pandas as pd, polars as pl
from config import DATA
ALLOWED = {"none", "directed_transfer", "soft_play", "coordinated_isolation", "other_coordination"}
EV = [f"evidence_hand_{i}" for i in range(1, 6)]
sample = pd.read_csv(DATA / "sample_submission.csv"); pairs = pd.read_csv(DATA / "evaluation_pairs.csv")
hands = pl.read_parquet(DATA / "hands.parquet", columns=["hand_id", "phase"])
seats = pl.read_parquet(DATA / "seats.parquet", columns=["hand_id", "player_id"]).with_columns(present=pl.lit(True))
for path in sys.argv[1:]:
    raw = pd.read_csv(path, keep_default_na=False, dtype=str)          # read as text: catches empty cells that NaN-parsing would hide
    sub = pd.read_csv(path); ok = True
    def check(name, cond, detail=""):
        global ok
        ok &= bool(cond); print(f"  [{'OK' if cond else 'FAIL'}] {name} {detail}")
    print(f"\n=== {path}")
    check("columns identical to sample_submission.csv (names and order)", list(sub.columns) == list(sample.columns), str(list(sub.columns)))
    check("one row per pair_id in evaluation_pairs.csv, none missing/extra/duplicated", len(sub) == len(pairs) and sub.pair_id.is_unique and set(sub.pair_id) == set(pairs.pair_id), f"rows={len(sub)}")
    check("no empty cells anywhere", not (raw == "").any().any() and not sub.isna().any().any())
    check("risk_score numeric within [0, 1]", pd.to_numeric(sub.risk_score, errors="coerce").between(0, 1).all(), f"min={sub.risk_score.min():.6f} max={sub.risk_score.max():.6f}")
    check("predicted_behavior in the allowed set", set(sub.predicted_behavior) <= ALLOWED, str(sub.predicted_behavior.value_counts().to_dict()))
    long = sub.melt(id_vars="pair_id", value_vars=EV, var_name="slot", value_name="hand_id"); used = long[long.hand_id != "NO_EVIDENCE"]
    check("no hand repeated within a row", not used.duplicated(["pair_id", "hand_id"]).any())
    # NO_EVIDENCE only in trailing positions (ranked list, unused slots at the end)
    filled = (sub[EV] != "NO_EVIDENCE").values; trailing = all((np.diff(r.astype(int)) <= 0).all() for r in filled)
    check("NO_EVIDENCE only after the submitted hands", trailing, f"rows with <5 hands: {int((filled.sum(1) < 5).sum())}")
    u = pl.DataFrame(used[["pair_id", "hand_id"]]).join(hands, on="hand_id", how="left")
    check("every submitted hand exists and is an evaluation-period hand", u["phase"].is_not_null().all() and (u["phase"] == "evaluation").all(), f"hands cited={u.height}")
    pp = pl.DataFrame(pairs[["pair_id", "player_1", "player_2"]]); u = u.join(pp, on="pair_id")
    u = u.join(seats.rename({"player_id": "player_1", "present": "p1"}), on=["hand_id", "player_1"], how="left").join(seats.rename({"player_id": "player_2", "present": "p2"}), on=["hand_id", "player_2"], how="left")
    both = u["p1"].fill_null(False) & u["p2"].fill_null(False)
    check("every submitted hand contains BOTH players of the pair", both.all(), f"violations={int((~both).sum())}")
    print("  RESULT:", "ALL CHECKS PASSED" if ok else "PROBLEMS FOUND")
