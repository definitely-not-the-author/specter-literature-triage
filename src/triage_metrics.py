"""Shared ranking metrics for the SIGIR 2027 revision.

Conventions (one place, so every table uses the same definitions):
- Ranking order: descending score; ties broken by input order (stable sort),
  so results are deterministic for a fixed record order.
- AP: mean of precision@rank over the ranks of the positives, computed on that
  same tie-broken order (not sklearn's tie-grouped AP).
- P@k: positives in the top k divided by k (TREC convention, also when n < k).
- depth@r: 1-indexed length of the shortest prefix holding
  ceil(r * total_positives) positives.
- Zero positives: AP, recall and depth are NaN.
"""
import math

import numpy as np


def rank_order(scores):
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def ranked_labels(y, scores):
    return np.asarray(y, dtype=int)[rank_order(scores)]


def average_precision(y, scores):
    r = ranked_labels(y, scores)
    if r.sum() == 0:
        return float("nan")
    hits = np.cumsum(r)
    return float(np.mean(hits[r == 1] / (np.flatnonzero(r) + 1)))


def precision_at_k(y, scores, k):
    return float(ranked_labels(y, scores)[:k].sum() / k)


def recall_at_k(y, scores, k):
    r = ranked_labels(y, scores)
    return float(r[:k].sum() / r.sum()) if r.sum() else float("nan")


def depth_at_recall(y, scores, recall):
    r = ranked_labels(y, scores)
    if r.sum() == 0:
        return float("nan")
    need = math.ceil(recall * r.sum() - 1e-9)  # guard 0.7*10 = 7.000000000000001
    return int(np.argmax(np.cumsum(r) >= need) + 1)


def evaluate(y, scores, cutoffs=(25, 50, 100), recalls=(0.9, 0.95)):
    n = len(y)
    out = {"n": n, "positives": int(np.sum(y)), "ap": average_precision(y, scores)}
    for k in cutoffs:
        out[f"p_at_{k}"] = precision_at_k(y, scores, k)
        out[f"recall_at_{k}"] = recall_at_k(y, scores, k)
    for rec in recalls:
        d = depth_at_recall(y, scores, rec)
        tag = int(round(rec * 100))
        out[f"depth_at_{tag}"] = d
        out[f"depth_frac_at_{tag}"] = d / n
    return out
