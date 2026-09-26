"""Pre-submission guard: the new file must differ from the reference only in the columns named.
usage: python3 check_sub.py work/submission_vNN.csv work/submission.csv evidence|risk|behavior[,...]"""
import sys, pandas as pd
ref, new, allow = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), set(sys.argv[3].split(","))
m = ref.merge(new, on="pair_id", suffixes=("_r", "_n")); assert len(m) == len(ref) == len(new)
ev = [f"evidence_hand_{i}" for i in range(1, 6)]
risk_same = (m.risk_score_r - m.risk_score_n).abs().max() < 1e-9
beh_same = (m.predicted_behavior_r == m.predicted_behavior_n).all()
ev_changed = int((m[[c + "_r" for c in ev]].values != m[[c + "_n" for c in ev]].values).any(axis=1).sum())
print(f"risk identical: {risk_same}  behavior identical: {beh_same}  evidence rows changed: {ev_changed}/{len(m)}")
assert risk_same or "risk" in allow, "risk_score changed but was not expected to"
assert beh_same or "behavior" in allow, "predicted_behavior changed but was not expected to"
assert ev_changed == 0 or "evidence" in allow, "evidence changed but was not expected to"
print("OK")
