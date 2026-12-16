"""
07c: pre-specified paired contrasts (docs/sigir2027_analysis_plan.md).

Primary review: paired stratified bootstrap over records, difference averaged
over CV repeats, two-sided. CLEF: topic-level paired differences, bootstrap CI
over topics, two-sided Wilcoxon. Holm across C1-C3 x {AP, depth95} per dataset.
Sign convention: delta = A - B; favourable is dAP > 0 and d_depth < 0.

Example:
  python src/07c_sigir_contrasts.py \
    --primary outputs/sigir2027/nested_stacking_v1 \
    --clef outputs/sigir2027/clef_nested_v1 --out outputs/sigir2027/contrasts_v1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import triage_metrics as tm  # noqa: E402

ET = "learned_extratrees_specter_triage"
FULL = ("tar_lexical_semantic", ET)
CONTRASTS = {
    "C1_semantic_group": (FULL, ("tar_lexical", ET)),
    "C2_specter_specific": (FULL, ("tar_lexical_semantic_minus_specter", ET)),
    "C3_stack_vs_tar": (FULL, ("none", "tar_tfidf_logreg")),
}
ENDPOINTS = {"ap": tm.average_precision,
             "depth_frac_95": lambda y, s: tm.depth_at_recall(y, s, 0.95) / len(y)}
N_BOOT = 2000


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[j]))
        adj[j] = running
    return adj


def two_sided(d):
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def primary(long, rng):
    long = long[long["tar_mode"] == "nested"]
    need = {m for pair in CONTRASTS.values() for m in pair}
    wide = {}  # (fs, model) -> array [repeat, record] aligned by record_id
    ids = np.sort(long["record_id"].unique())
    for (fs, m), g in long.groupby(["feature_set", "model"]):
        if (fs, m) in need:
            p = g.pivot(index="record_id", columns="repeat", values="score").loc[ids]
            wide[(fs, m)] = p.to_numpy().T
    y = long.drop_duplicates("record_id").set_index("record_id").loc[ids, "label"].to_numpy()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = [np.arange(len(y))] + [
        np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for _ in range(N_BOOT)]
    rows = []
    for cname, (a, b) in CONTRASTS.items():
        for ename, f in ENDPOINTS.items():
            d = np.array([np.mean([f(y[i], sa[i]) - f(y[i], sb[i])
                                   for sa, sb in zip(wide[a], wide[b])]) for i in boots])
            rows.append({"dataset": "primary", "contrast": cname, "endpoint": ename,
                         "A": "/".join(a), "B": "/".join(b), "n_units": int(y.size),
                         "delta": d[0], "ci_low": np.percentile(d[1:], 2.5),
                         "ci_high": np.percentile(d[1:], 97.5), "p": two_sided(d[1:]),
                         "test": "paired stratified bootstrap over records, mean over repeats"})
    return rows


def clef(metrics, rng):
    m = metrics[metrics["repeat"] >= 0].groupby(["topic_id", "feature_set", "model"])[
        ["ap", "depth_frac_at_95"]].mean().rename(columns={"depth_frac_at_95": "depth_frac_95"})
    rows, per_topic = [], []
    for cname, (a, b) in CONTRASTS.items():
        A, B = m.xs(a, level=[1, 2]), m.xs(b, level=[1, 2])
        for ename in ENDPOINTS:
            d = (A[ename] - B[ename]).dropna()
            boot = [rng.choice(d.to_numpy(), len(d)).mean() for _ in range(N_BOOT)]
            tie = 0.005
            better = (d > tie) if ename == "ap" else (d < -tie)
            worse = (d < -tie) if ename == "ap" else (d > tie)
            rows.append({"dataset": "clef", "contrast": cname, "endpoint": ename,
                         "A": "/".join(a), "B": "/".join(b), "n_units": len(d),
                         "delta": d.mean(), "median_delta": d.median(),
                         "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                         "p": wilcoxon(d).pvalue, "wins": int(better.sum()),
                         "ties": int(len(d) - better.sum() - worse.sum()), "losses": int(worse.sum()),
                         "test": "two-sided Wilcoxon over topics; bootstrap CI over topics"})
            per_topic.append(d.rename(f"{cname}:{ename}"))
    pt = pd.concat(per_topic, axis=1)
    for c in CONTRASTS:  # sign disagreement between endpoints
        fav_ap, fav_depth = pt[f"{c}:ap"] > 0, pt[f"{c}:depth_frac_95"] < 0
        pt[f"{c}:disagree"] = fav_ap != fav_depth  # pre-registered: sign only
        # sensitivity (not pre-registered): clear opposite directions beyond the tie bands
        ap_d, dp_d = pt[f"{c}:ap"], pt[f"{c}:depth_frac_95"]
        pt[f"{c}:disagree_clear"] = ((ap_d > 0.005) & (dp_d > 0.005)) | ((ap_d < -0.005) & (dp_d < -0.005))
    return rows, pt


CAL_CONTRASTS = {  # (features, start) A vs B; docs/sigir2027_analysis_plan.md addendum
    "C4_semantic_features_in_cal": (("text+scores", "bm25_score"), ("text", "bm25_score")),
    "C5_semantic_start": (("text", "specter_score"), ("text", "bm25_score")),
}
CAL_ENDPOINTS = {"frac_to_95": -1, "recall_at_10pct": 1}  # sign of "favourable"


def clef_cal(per_topic, rng):
    t = per_topic.set_index(["topic_id", "features", "start"])
    rows = []
    for cname, (a, b) in CAL_CONTRASTS.items():
        A, B = t.xs(a, level=[1, 2]), t.xs(b, level=[1, 2])
        for ename, sign in CAL_ENDPOINTS.items():
            d = (A[ename] - B[ename]).dropna()
            boot = [rng.choice(d.to_numpy(), len(d)).mean() for _ in range(N_BOOT)]
            good, bad = sign * d > 0.005, sign * d < -0.005
            rows.append({"dataset": "clef_cal", "contrast": cname, "endpoint": ename,
                         "A": "/".join(a), "B": "/".join(b), "n_units": len(d),
                         "delta": d.mean(), "median_delta": d.median(),
                         "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                         "p": wilcoxon(d).pvalue, "wins": int(good.sum()),
                         "ties": int(len(d) - good.sum() - bad.sum()), "losses": int(bad.sum()),
                         "test": "two-sided Wilcoxon over topics; bootstrap CI over topics"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--clef", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clef-cal", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; pick a new versioned --out.")
    out.mkdir(parents=True)
    rng = np.random.default_rng(20261216)

    res = primary(pd.read_csv(Path(args.primary) / "heldout_scores.csv.gz"), rng)
    if args.clef:
        rows, pt = clef(pd.read_csv(Path(args.clef) / "metrics_per_topic.csv"), rng)
        res += rows
        pt.to_csv(out / "clef_per_topic_deltas.csv")
    if args.clef_cal:
        res += clef_cal(pd.read_csv(Path(args.clef_cal) / "cal_per_topic.csv"), rng)
    res = pd.DataFrame(res)
    res["p_holm"] = res.groupby("dataset")["p"].transform(holm)
    res.to_csv(out / "contrasts.csv", index=False)
    print(res.drop(columns=["A", "B", "test"]).round(4).to_string())


if __name__ == "__main__":
    main()
