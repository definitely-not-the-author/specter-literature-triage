"""
06e: per-topic strict nested stacking on CLEF-TAR 2017 (SIGIR 2027 revision).

Runs the 05h fold logic (nested TAR, grouped feature ablation) inside each
eligible topic, from the saved 06d candidate file (text, labels, label-free
scores). Supervised within-topic ranking, NOT transfer: every model is trained
on ~80% of that topic's labels.

Differences from legacy 06d (documented, intentional):
  - 06d fitted TAR on outer-train and fed its IN-SAMPLE outer-train
    predictions to ExtraTrees (train/test feature shift). Here outer-train TAR
    features are inner OOF, as in 05h.
  - The 05h feature construction (TAR rank/top-100 + agreement features) is
    used so primary and CLEF stacks match; 06d's length features are dropped.
Duplicate PMIDs within a topic are dropped (see main()).
Eligibility: >= 5 positives and >= 5 negatives (5-fold stratified CV).

Example:
  python src/06e_clef_nested_stacking.py --out-dir outputs/sigir2027/clef_nested_v1
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("h05", HERE / "05h_nested_stacking.py")
h = importlib.util.module_from_spec(_s)
_s.loader.exec_module(h)
tm = h.tm

# CLEF column layout (06d): no RQ/proposal texts; MedCPT available.
h.LEXICAL = ["keyword_score", "bm25_score", "tfidf_score"]
h.SEMANTIC = ["minilm_score", "specter_score", "medcpt_score"]
h.ORDER = h.LEXICAL + h.SEMANTIC + [h.TAR]
h.LEX_MEAN = ["bm25_score", "tfidf_score"]          # 06d lexical list
h.LEGACY_DENSE = ["minilm_score", "specter_score", "medcpt_score"]
FEATURE_SETS = {
    "tar_only": [h.TAR],
    "tar_lexical": [h.TAR] + h.LEXICAL,
    "tar_lexical_semantic": [h.TAR] + h.LEXICAL + h.SEMANTIC,
    "tar_lexical_semantic_minus_specter": [h.TAR] + h.LEXICAL + ["minilm_score", "medcpt_score"],
    "lexical_semantic_no_tar": h.LEXICAL + h.SEMANTIC,
}
LEGACY = {"tar_tfidf_logreg_oof_score": "legacy_tar",
          "learned_extratrees_oof_score": "legacy_et_no_tar",
          "tar_augmented_extratrees_oof_score": "legacy_tar_et"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="outputs/public_benchmark/clef_tar_ranking_scores_with_oof.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--topics", nargs="*", default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; pick a new versioned --out-dir.")
    out.mkdir(parents=True)

    cols = ["topic_id", "record_id", "title", "abstract", "is_relevant"] + \
        h.LEXICAL + h.SEMANTIC + list(LEGACY)
    df_all = pd.read_csv(args.input, usecols=cols)
    # 06d keeps duplicate PMIDs within a topic (608 ids / 1,218 rows, 21
    # positives; labels agree). Copies fall in different folds -> duplicate
    # leakage and double-counted positives. Keep the first copy.
    n_before = len(df_all)
    df_all = df_all.drop_duplicates(["topic_id", "record_id"], keep="first")
    dedup = {"rows_before": n_before, "rows_after": len(df_all)}
    print(f"Within-topic dedup: {n_before} -> {len(df_all)} rows", flush=True)
    models = {h.ET: h.legacy.make_models()[h.ET]}
    rows, skipped, t0 = [], [], time.time()

    for topic, df in df_all.groupby("topic_id", sort=True):
        if args.topics and topic not in args.topics:
            continue
        df = df.reset_index(drop=True)
        y = df["is_relevant"].astype(int).to_numpy()
        if y.sum() < 5 or (len(y) - y.sum()) < 5:
            skipped.append({"topic_id": topic, "n": len(y), "positives": int(y.sum())})
            continue
        assert df["record_id"].is_unique
        text = (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.strip()

        def emit(r, seed, k, fs, m, idx, s):
            rows.append(pd.DataFrame({
                "topic_id": topic, "repeat": r, "seed": seed, "fold": k,
                "feature_set": fs, "model": m, "record_id": df["record_id"].iloc[idx].to_numpy(),
                "label": y[idx], "score": s}))

        everyone = np.arange(len(df))
        for c in h.LEXICAL + h.SEMANTIC:  # label-free: one ranking per topic
            emit(-1, -1, -1, "label_free", c, everyone, df[c].fillna(0).to_numpy())
        for c, name in LEGACY.items():
            emit(-1, -1, -1, "legacy_06d", name, everyone, df[c].to_numpy())

        for r in range(args.repeats):
            seed = args.base_seed + r
            for k, (tr, te) in enumerate(
                    StratifiedKFold(5, shuffle=True, random_state=seed).split(df, y)):
                scores, _, tar_te, _ = h.run_outer_fold(
                    df, y, text, tr, te, seed, "nested", FEATURE_SETS, models)
                scores[("none", "tar_tfidf_logreg")] = tar_te
                for (fs, m), s in scores.items():
                    emit(r, seed, k, fs, m, te, s)
            print(f"[{time.time() - t0:6.0f}s] {topic} n={len(y)} pos={y.sum()} repeat {r}",
                  flush=True)

    long = pd.concat(rows, ignore_index=True)
    long.to_csv(out / "heldout_scores.csv.gz", index=False)
    pd.DataFrame(skipped).to_csv(out / "skipped_topics.csv", index=False)

    metrics = []
    for key, g in long.groupby(["topic_id", "feature_set", "model", "repeat"]):
        assert g["record_id"].is_unique  # one score per record per repeat
        row = dict(zip(["topic_id", "feature_set", "model", "repeat"], key))
        row.update(tm.evaluate(g["label"].to_numpy(), g["score"].to_numpy()))
        metrics.append(row)
    pd.DataFrame(metrics).to_csv(out / "metrics_per_topic.csv", index=False)

    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    (out / "manifest.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "git_head": rev.stdout.strip(), "args": vars(args),
        "input_sha256": h.sha256(args.input), "feature_sets": FEATURE_SETS,
        "skipped": skipped, "dedup": dedup, "runtime_s": round(time.time() - t0, 1)}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
