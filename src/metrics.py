"""Local implementation of the competition metric.

Score = 0.70 * PairAP + 0.20 * EvidenceMAP@5 + 0.10 * BehaviorMAP
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from config import FAMILIES


def pair_ap(y_true, risk):
    return float(average_precision_score(y_true, risk))


def ap_at_5(ranked, relevant):
    """ranked: list of hand ids (<=5, no NO_EVIDENCE); relevant: set of planted hands."""
    if not relevant:
        return 0.0
    hits, s = 0, 0.0
    for k, h in enumerate(ranked[:5], 1):
        if h in relevant:
            hits += 1
            s += hits / k
    return s / min(len(relevant), 5)


def evidence_map5(sub: pd.DataFrame, evidence: pd.DataFrame, positive_pairs):
    """sub: pair_id + evidence_hand_1..5; evidence: pair_id, hand_id (planted). Averaged over positive pairs."""
    rel = evidence.groupby("pair_id").hand_id.apply(set).to_dict()
    cols = [f"evidence_hand_{i}" for i in range(1, 6)]
    s = sub.set_index("pair_id")
    scores = []
    for p in positive_pairs:
        if p not in s.index:
            scores.append(0.0)
            continue
        ranked = [h for h in s.loc[p, cols].tolist() if isinstance(h, str) and h != "NO_EVIDENCE"]
        scores.append(ap_at_5(ranked, rel.get(p, set())))
    return float(np.mean(scores)) if scores else 0.0


def behavior_map(true_family, pred_family, risk):
    """Macro one-vs-rest AP over the three disclosed families.
    true_family: array of family strings ('none' for negatives). pred_family: predicted strings.
    class score = risk when that family is predicted else 0."""
    true_family = np.asarray(true_family)
    pred_family = np.asarray(pred_family)
    risk = np.asarray(risk, dtype=float)
    aps = []
    for f in FAMILIES:
        y = (true_family == f).astype(int)
        if y.sum() == 0:
            aps.append(0.0)
            continue
        s = np.where(pred_family == f, risk, 0.0)
        aps.append(average_precision_score(y, s))
    return float(np.mean(aps))


def total_score(pair_ap_, ev_map5, beh_map):
    return 0.7 * pair_ap_ + 0.2 * ev_map5 + 0.1 * beh_map


# ---- exact host implementation (florianderoofr/slash-poker-competition-metric): stable sort, ties broken by row (pair_id) order
def host_average_precision(y_true, scores):
    y_true = np.asarray(y_true); scores = np.asarray(scores, dtype=float)
    positives = int(y_true.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort"); ranked = y_true[order]
    return float(np.sum((np.cumsum(ranked) / np.arange(1, len(ranked) + 1)) * ranked) / positives)


def host_behavior_map(true_family, pred_family, risk):
    """Rows must already be in pair_id order (the host sorts the solution by pair_id before scoring)."""
    true_family = np.asarray(true_family); pred_family = np.asarray(pred_family); risk = np.asarray(risk, dtype=float)
    return float(np.mean([host_average_precision((true_family == f).astype(int), np.where(pred_family == f, risk, 0.0)) for f in FAMILIES]))
