"""
05h: strict nested stacking for the TAR-augmented reranker (SIGIR 2027 revision).

Legacy 05c merged the *global* 5-fold TAR OOF scores from 05g and their
pool-wide rank/top-100 features into a second CV. Outer-test records got clean
TAR scores (05g/05c folds coincide), but outer-TRAIN records' TAR features came
from TAR models fitted on outer-test labels (BIBM R2 Q1, R4 M3).

Modes
  global : legacy construction (global TAR column, pool-wide ranks). Seed 42
           reproduces the legacy split; kept only to measure the leak.
  nested : per outer fold, TAR features for outer-train records are inner OOF
           predictions on outer-train only; outer-test records are scored by a
           TAR model refit on the full outer-train. TAR rank/top-100 features
           are referenced to the outer-train inner-OOF distribution.

Label-free score columns (from 04/05, computed without labels) keep pool-wide
ranks: transductive use of the unlabelled candidate pool, no labels involved.

Feature sets are grouped ablations: a group's derived rank/flag/agreement
features disappear with the group. Models: the legacy ExtraTrees and logistic
pipelines from 05c (unchanged), plus optional nested model selection over all
05c models by inner-CV AP on the outer-train partition.

Example:
  python src/05h_nested_stacking.py --repeats 10 \
      --out-dir outputs/sigir2027/nested_stacking_v1
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import triage_metrics as tm  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "legacy05c", HERE / "05c_train_learned_hybrid_reranker.py")
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)

TAR = "tar_tfidf_logreg_score"
LEXICAL = ["keyword_score", "tfidf_score", "bm25_score"]
SEMANTIC = ["minilm_score", "pubmedbert_score", "specter_score",
            "specter_rq_similarity", "specter_proposal_similarity",
            "specter_hybrid_score"]  # hybrid = 0.65 rq + 0.10 proposal + 0.25 keyword
SPECTER = ["specter_score", "specter_rq_similarity",
           "specter_proposal_similarity", "specter_hybrid_score"]
ORDER = LEXICAL + SEMANTIC + [TAR]  # legacy column order (affects tree RNG)
# Legacy 05c dense list names specter_rq_score/specter_proposal_score, which do
# not exist, so its dense mean is minilm+specter only. Reproduced verbatim.
LEGACY_DENSE = ["minilm_score", "specter_score"]
LEX_MEAN = LEXICAL  # 06e overrides these module constants for CLEF-TAR

FEATURE_SETS = {
    "tar_only": [TAR],
    "tar_lexical": [TAR] + LEXICAL,
    "tar_lexical_semantic": [TAR] + LEXICAL + SEMANTIC,  # legacy TAR-augmented
    "tar_lexical_semantic_minus_specter":
        [TAR] + LEXICAL + [c for c in SEMANTIC if c not in SPECTER],
    "lexical_semantic_no_tar": LEXICAL + SEMANTIC,  # legacy "non-TAR"; uses labels
}
SELECT_ON = "tar_lexical_semantic"
ET = "learned_extratrees_specter_triage"
LR = "learned_logistic_specter_triage"


def make_tar():
    """Identical to the 05g TF-IDF + logistic regression TAR baseline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2), min_df=2, max_df=0.95,
                                  max_features=100_000, sublinear_tf=True)),
        ("clf", LogisticRegression(solver="liblinear", class_weight="balanced",
                                   max_iter=2000, random_state=42)),
    ])


def pct_rank(values, ref):
    """pandas rank(method='average', pct=True) of values against ref."""
    ref = np.sort(np.asarray(ref, dtype=float))
    lo = np.searchsorted(ref, values, "left")
    hi = np.searchsorted(ref, values, "right")
    return (lo + hi + 1) / 2 / len(ref), hi


def augment(frame, cols, refs, n_pool):
    """Legacy add_augmented_features, with ranks taken against refs[col]."""
    cols = [c for c in ORDER if c in cols]
    out = {c: frame[c].to_numpy(float) for c in cols}
    for c in cols:
        ref = refs[c]
        pct, hi = pct_rank(out[c], ref)
        out[f"{c}_rank_pct"] = pct
        # top-100 of the pool, rescaled to the reference size
        out[f"{c}_top100_flag"] = ((len(ref) - hi) < 100 * len(ref) / n_pool).astype(int)
    X = pd.DataFrame(out, index=frame.index)
    mat = X[cols]
    X["score_mean"], X["score_std"], X["score_max"] = mat.mean(axis=1), mat.std(axis=1), mat.max(axis=1)
    lex = [c for c in LEX_MEAN if c in cols]
    dense = [c for c in LEGACY_DENSE if c in cols]
    if lex:
        X["lexical_score_mean"] = X[lex].mean(axis=1)
    if dense:
        X["dense_score_mean"] = X[dense].mean(axis=1)
    if lex and dense:
        X["lexical_minus_dense"] = X["lexical_score_mean"] - X["dense_score_mean"]
        X["dense_minus_lexical"] = -X["lexical_minus_dense"]
    X["n_methods_top100"] = X[[f"{c}_top100_flag" for c in cols]].sum(axis=1)
    return X


def proba(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") \
        else model.decision_function(X)


def tar_features(text, y, train_idx, test_idx, seed):
    """Nested TAR: inner OOF on outer-train, refit on outer-train for test."""
    tr_scores = np.zeros(len(train_idx))
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    for a, b in inner.split(train_idx, y[train_idx]):
        m = make_tar().fit(text.iloc[train_idx[a]], y[train_idx[a]])
        tr_scores[b] = proba(m, text.iloc[train_idx[b]])
    m = make_tar().fit(text.iloc[train_idx], y[train_idx])
    return tr_scores, proba(m, text.iloc[test_idx])


def select_model(models, X, y, seed, n_inner=3):
    """Pick the model with the best mean inner-CV AP (outer-train only)."""
    cv = StratifiedKFold(n_inner, shuffle=True, random_state=seed)
    best, best_ap = None, -1.0
    for name, model in models.items():
        aps = []
        for a, b in cv.split(X, y):
            m = clone(model).fit(X.iloc[a], y[a])
            aps.append(tm.average_precision(y[b], proba(m, X.iloc[b])))
        if np.mean(aps) > best_ap:
            best, best_ap = name, float(np.mean(aps))
    return best


def run_outer_fold(df, y, text, train_idx, test_idx, seed, mode, feature_sets,
                   models, select_models=None):
    """Return ({(set, model): test_scores}, {set: X_train}, tar_test, chosen).

    Uses y only at train_idx (for fitting). Tests perturb y[test_idx] and check
    every output is unchanged.
    """
    n_pool = len(df)
    refs = {c: df[c].to_numpy(float) for c in LEXICAL + SEMANTIC}
    tr, te = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    if mode == "nested":
        tr[TAR], te[TAR] = tar_features(text, y, train_idx, test_idx, seed)
        refs[TAR] = tr[TAR].to_numpy()
    else:  # legacy global column, pool-wide reference
        refs[TAR] = df[TAR].to_numpy(float)
    y_tr = y[train_idx]
    scores, X_trains, chosen = {}, {}, None
    for set_name, cols in feature_sets.items():
        X_tr = augment(tr, cols, refs, n_pool)
        X_te = augment(te, cols, refs, n_pool)[X_tr.columns]
        X_trains[set_name] = X_tr
        for name, model in models.items():
            scores[(set_name, name)] = proba(clone(model).fit(X_tr, y_tr), X_te)
        if select_models and set_name == SELECT_ON:
            chosen = select_model(select_models, X_tr, y_tr, seed)
            m = clone(select_models[chosen]).fit(X_tr, y_tr)
            scores[(set_name, "nested_selected")] = proba(m, X_te)
    return scores, X_trains, te[TAR].to_numpy(float), chosen


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--input", default="outputs/ranking_scores.csv")
    ap.add_argument("--global-tar", default="outputs/ranking_scores_with_tar_baseline.csv",
                    help="Legacy 05g output; used only by --modes global.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--modes", nargs="+", default=["global", "nested"])
    ap.add_argument("--no-select", action="store_true",
                    help="Skip nested model selection (faster).")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; pick a new versioned --out-dir.")
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    assert df["record_id"].is_unique
    y = df["is_relevant"].astype(int).to_numpy()
    text = (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.strip()
    if "global" in args.modes:
        g = pd.read_csv(args.global_tar)[["record_id", TAR]]
        df = df.merge(g, on="record_id", how="left", validate="1:1")
        assert df[TAR].notna().all()

    all_models = legacy.make_models()
    models = {k: all_models[k] for k in (ET, LR)}
    select_models = None if args.no_select else all_models

    rows, chosen_rows, t0 = [], [], time.time()
    for r in range(args.repeats):
        seed = args.base_seed + r
        outer = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(df, y))
        for mode in args.modes:
            if mode == "global" and seed != 42:
                continue  # global TAR column only exists for the legacy split
            for k, (tr, te) in enumerate(outer):
                scores, _, tar_te, chosen = run_outer_fold(
                    df, y, text, tr, te, seed, mode, FEATURE_SETS, models,
                    select_models)
                scores[("none", "tar_tfidf_logreg")] = tar_te
                for (fs, m), s in scores.items():
                    rows.append(pd.DataFrame({
                        "repeat": r, "seed": seed, "fold": k, "tar_mode": mode,
                        "feature_set": fs, "model": m,
                        "record_id": df["record_id"].iloc[te].to_numpy(),
                        "label": y[te], "score": s}))
                if chosen:
                    chosen_rows.append({"repeat": r, "seed": seed, "fold": k,
                                        "tar_mode": mode, "chosen": chosen})
                print(f"[{time.time() - t0:7.0f}s] repeat {r} {mode} fold {k}"
                      + (f" selected={chosen}" if chosen else ""), flush=True)

    long = pd.concat(rows, ignore_index=True)
    long.to_csv(out / "heldout_scores.csv.gz", index=False)
    pd.DataFrame(chosen_rows).to_csv(out / "selected_models.csv", index=False)

    metrics = []
    for key, g in long.groupby(["tar_mode", "feature_set", "model", "repeat", "seed"]):
        assert g["record_id"].is_unique and len(g) == len(df)  # one score per record
        row = dict(zip(["tar_mode", "feature_set", "model", "repeat", "seed"], key))
        row.update(tm.evaluate(g["label"].to_numpy(), g["score"].to_numpy()))
        row["ap_mean_over_folds"] = g.groupby("fold").apply(
            lambda f: tm.average_precision(f["label"].to_numpy(), f["score"].to_numpy()),
            include_groups=False).mean()
        metrics.append(row)
    pd.DataFrame(metrics).to_csv(out / "metrics_per_repeat.csv", index=False)

    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "src"],
                           capture_output=True, text=True).stdout.strip()
    manifest = {
        "command": " ".join(sys.argv), "git_head": rev.stdout.strip(),
        "src_dirty": bool(dirty), "args": vars(args),
        "inputs": {args.input: sha256(args.input)} | (
            {args.global_tar: sha256(args.global_tar)} if "global" in args.modes else {}),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "platform": platform.platform(), "runtime_s": round(time.time() - t0, 1),
        "feature_sets": FEATURE_SETS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
