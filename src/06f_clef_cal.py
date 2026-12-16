"""
06f: BMI-style continuous active learning on CLEF-TAR 2017 (SIGIR 2027 revision).

Per eligible topic (>=5 positives and negatives, PMIDs deduplicated as in 06e), 2x2:
  features {text, text+scores} x start {bm25_score, specter_score}.
Batches start at 25 and grow by ceil(b/10) each round; TF-IDF+LR is refitted on
screened labels only (05i.simulate). Labels counted include the start batches.
See docs/sigir2027_analysis_plan.md (addendum) for contrasts C4/C5.

Example:
  python src/06f_clef_cal.py --out-dir outputs/sigir2027/clef_cal_v1
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("i05", HERE / "05i_cal_simulation.py")
cal = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cal)

SCORES = ["keyword_score", "bm25_score", "tfidf_score", "minilm_score",
          "specter_score", "medcpt_score"]
STARTS = ["bm25_score", "specter_score"]
FEATURES = ["text", "text+scores"]
BUDGETS = [0.05, 0.10, 0.20, 0.30]


def run_topic(args):
    topic, df, seed = args
    y = df["is_relevant"].astype(int).to_numpy()
    n, total = len(y), int(y.sum())
    text = (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.strip()
    X_text = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                             min_df=2, max_df=0.95, max_features=100_000,
                             sublinear_tf=True).fit_transform(text)
    X_sc = csr_matrix(StandardScaler().fit_transform(df[SCORES].fillna(0)))
    feats = {"text": X_text.tocsr(), "text+scores": hstack([X_text, X_sc]).tocsr()}
    rows, curves = [], []
    for f in FEATURES:
        for st in STARTS:
            t0 = time.time()
            order = cal.simulate(feats[f], y, df[st].fillna(0).to_numpy(), 25,
                                 np.random.default_rng(seed), grow=True,
                                 stop_when_complete=True)
            found = np.full(n, total)  # after the last positive, recall stays 1
            found[:len(order)] = np.cumsum(y[order])
            row = {"topic_id": topic, "features": f, "start": st, "n": n,
                   "positives": total, "labels_used": len(order),
                   "runtime_s": round(time.time() - t0, 1)}
            for b in BUDGETS:
                row[f"recall_at_{int(b * 100)}pct"] = found[int(np.ceil(b * n)) - 1] / total
            for r in (0.9, 0.95, 1.0):
                k = int(np.argmax(found >= int(np.ceil(r * total - 1e-9))) + 1)
                row[f"frac_to_{int(r * 100)}"] = k / n
            rows.append(row)
            grid = np.unique(np.linspace(1, n, 200).astype(int))
            curves.append(pd.DataFrame({"topic_id": topic, "features": f, "start": st,
                                        "frac_labelled": grid / n,
                                        "recall": found[grid - 1] / total}))
    return rows, pd.concat(curves)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="outputs/public_benchmark/clef_tar_ranking_scores_with_oof.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topics", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; pick a new versioned --out-dir.")
    out.mkdir(parents=True)

    df = pd.read_csv(args.input, usecols=["topic_id", "record_id", "title", "abstract",
                                          "is_relevant"] + SCORES)
    df = df.drop_duplicates(["topic_id", "record_id"], keep="first")  # as in 06e
    jobs = []
    for topic, g in df.groupby("topic_id", sort=True):
        pos = int(g["is_relevant"].sum())
        if pos < 5 or len(g) - pos < 5 or (args.topics and topic not in args.topics):
            continue
        jobs.append((topic, g.reset_index(drop=True), args.seed))
    jobs.sort(key=lambda j: -len(j[1]))  # largest first for load balance

    t0, rows, curves = time.time(), [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for r, c in ex.map(run_topic, jobs):
            rows += r
            curves.append(c)
            print(f"[{time.time() - t0:6.0f}s] {r[0]['topic_id']} n={r[0]['n']}", flush=True)
    pd.DataFrame(rows).to_csv(out / "cal_per_topic.csv", index=False)
    pd.concat(curves).to_csv(out / "cal_curves.csv.gz", index=False)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    (out / "manifest.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "git_head": rev.stdout.strip(), "args": vars(args),
        "topics": [j[0] for j in jobs], "runtime_s": round(time.time() - t0, 1)}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
