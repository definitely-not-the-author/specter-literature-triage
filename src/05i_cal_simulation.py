"""
05i: leakage-free continuous active learning (CAL) simulation (SIGIR 2027 revision).

Replaces 05e for reporting. 05e read outputs/ranking_scores_with_learned_reranker.csv
and used tar_tfidf_logreg_score (global OOF, built from ALL labels) and its
rank/flag features, plus a stopping rule that needs the hidden total (BIBM R2 Q2).

Protocol (one run):
  1. Start: screen the top `batch` records of a label-free ranking
     (--start ranking) or a uniform random sample of `batch` records
     (--start random). Repeat until the screened set has both classes.
  2. Each round: fit a classifier on screened labels only; screen the
     top `batch` unscreened records by predicted relevance.
  3. Every screened record counts as one label (seed batches included).
The TF-IDF vocabulary/IDF is fitted once on all candidate texts (unlabelled,
transductive). Label-free scores are optional features (--features text+scores).
No stopping rule is simulated: we report recall at fixed label budgets and the
retrospective labels-to-reach-recall (needs known total positives; descriptive).

Example:
  python src/05i_cal_simulation.py --out-dir outputs/sigir2027/cal_v1
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LABEL_FREE = ["keyword_score", "tfidf_score", "bm25_score", "minilm_score",
              "pubmedbert_score", "specter_score", "specter_proposal_similarity",
              "specter_hybrid_score"]  # specter_rq_similarity == specter_score
BUDGET_FRACS = [0.05, 0.10, 0.20, 0.30, 0.50]


def simulate(X, y, start_scores, batch, rng, grow=False, stop_when_complete=False):
    """Return the screening order (record indices), labels used only once seen.

    grow: BMI-style batches, b <- b + ceil(b/10) after each round.
    stop_when_complete: end once every positive is screened. This is bookkeeping to
    save compute; it never influences which records are picked.
    """
    n = len(y)
    screened = np.zeros(n, bool)
    order = []
    scores = start_scores.astype(float)
    while not screened.all():
        cand = np.flatnonzero(~screened)
        # stable top-k with random tie-breaking
        pick = cand[np.lexsort((rng.random(len(cand)), -scores[cand]))[:batch]]
        screened[pick] = True
        order.extend(pick.tolist())
        if grow:
            batch += int(np.ceil(batch / 10))
        if stop_when_complete and y[screened].sum() == y.sum():
            break
        seen = y[screened]  # only labels of screened records
        if seen.min() == seen.max() or screened.all():
            continue  # keep the start ranking until both classes are seen
        clf = LogisticRegression(solver="liblinear", class_weight="balanced",
                                 max_iter=2000, random_state=0)
        clf.fit(X[screened], seen)
        scores = np.full(n, -np.inf)
        rest = np.flatnonzero(~screened)
        scores[rest] = clf.decision_function(X[rest])
    return np.array(order)


def summarise(order, y):
    n, total = len(y), int(y.sum())
    found = np.cumsum(y[order])
    out = {f"recall_at_{int(f * 100)}pct_labels": found[int(np.ceil(f * n)) - 1] / total
           for f in BUDGET_FRACS}
    for r in (0.9, 0.95, 1.0):
        need = int(np.ceil(r * total - 1e-9))
        k = int(np.argmax(found >= need) + 1)
        out[f"labels_to_{int(r * 100)}_recall"] = k
        out[f"frac_to_{int(r * 100)}_recall"] = k / n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="outputs/ranking_scores.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batches", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--start-col", default="specter_hybrid_score")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; pick a new versioned --out-dir.")
    out.mkdir(parents=True)

    df = pd.read_csv(args.input)
    assert "tar_tfidf_logreg_score" not in df.columns, "label-derived column in input"
    y = df["is_relevant"].astype(int).to_numpy()
    text = (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.strip()
    X_text = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                             min_df=2, max_df=0.95, max_features=100_000,
                             sublinear_tf=True).fit_transform(text)
    X_scores = csr_matrix(StandardScaler().fit_transform(df[LABEL_FREE].fillna(0)))
    feats = {"text": X_text.tocsr(), "text+scores": hstack([X_text, X_scores]).tocsr()}
    starts = {"ranking": df[args.start_col].fillna(0).to_numpy(), "random": None}

    rows, curves, t0 = [], [], time.time()
    for fname, X in feats.items():
        for start, s0 in starts.items():
            for b in args.batches:
                for seed in range(args.seeds):
                    rng = np.random.default_rng(seed)
                    s = rng.random(len(y)) if s0 is None else s0
                    order = simulate(X, y, s, b, rng)
                    assert sorted(order) == list(range(len(y)))
                    rows.append({"features": fname, "start": start, "batch": b,
                                 "seed": seed} | summarise(order, y))
                    found = np.cumsum(y[order])
                    curves.append(pd.DataFrame({
                        "features": fname, "start": start, "batch": b, "seed": seed,
                        "labels": np.arange(1, len(y) + 1)[b - 1::b],
                        "recall": found[b - 1::b] / y.sum()}))
                print(f"[{time.time() - t0:6.0f}s] {fname} {start} batch={b}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / "cal_runs.csv", index=False)
    pd.concat(curves).to_csv(out / "cal_curves.csv.gz", index=False)
    res.drop(columns="seed").groupby(["features", "start", "batch"]).agg(
        ["mean", "std", "min", "max"]).to_csv(out / "cal_summary.csv")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    (out / "manifest.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "git_head": rev.stdout.strip(), "args": vars(args),
        "label_free_features": LABEL_FREE, "runtime_s": round(time.time() - t0, 1)}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
