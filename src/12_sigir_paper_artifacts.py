"""
12: generate every SIGIR 2027 table/figure/macro from versioned outputs.

Writes LaTeX fragments and PDFs into paper/SIGIR2027/generated/. The paper
\\input{}s these, so no number is typed by hand. Full precision is kept until
formatting.

Example:
  python src/12_sigir_paper_artifacts.py --clef-nested outputs/sigir2027/clef_nested_v2 \
      --contrasts outputs/sigir2027/contrasts_v2
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import triage_metrics as tm  # noqa: E402

ET = "learned_extratrees_specter_triage"
STACKS = [  # (feature_set, model, label)
    ("none", "tar_tfidf_logreg", "TAR (TF-IDF + LR)"),
    ("tar_only", ET, "Stack: TAR only"),
    ("tar_lexical", ET, "Stack: TAR + lexical"),
    ("tar_lexical_semantic", ET, "Stack: TAR + lexical + semantic"),
    ("tar_lexical_semantic_minus_specter", ET, "\\quad -- SPECTER removed"),
    ("lexical_semantic_no_tar", ET, "Stack: lexical + semantic (no TAR)"),
]
LABEL_FREE_PRIMARY = [("bm25_score", "BM25"), ("tfidf_score", "TF-IDF"),
                      ("minilm_score", "MiniLM"), ("pubmedbert_score", "PubMedBERT"),
                      ("specter_score", "SPECTER"), ("hybrid_equal", "Hybrid (equal weights)"),
                      ("specter_hybrid_score", "\\quad hand-set 0.65/0.10/0.25")]


def hybrid_grid(ps, y, step=0.05):
    """Label-free hybrid w_q*query + w_p*protocol + w_k*keyword over the weight simplex."""
    mm = lambda s: (s - s.min()) / (s.max() - s.min())  # noqa: E731 (as in 05)
    parts = [mm(ps["specter_rq_similarity"]), mm(ps["specter_proposal_similarity"]),
             mm(ps["keyword_score"])]
    rows = []
    for i in range(int(round(1 / step)) + 1):
        for j in range(int(round(1 / step)) + 1 - i):
            w = (i * step, j * step, 1 - (i + j) * step)
            s = sum(wk * pk for wk, pk in zip(w, parts))
            rows.append({"ap": tm.average_precision(y, s), "d95": tm.depth_at_recall(y, s, 0.95) / len(y)})
    return pd.DataFrame(rows), sum(p / 3 for p in parts)
LABEL_FREE_CLEF = [("bm25_score", "BM25"), ("tfidf_score", "TF-IDF"), ("minilm_score", "MiniLM"),
                   ("specter_score", "SPECTER"), ("medcpt_score", "MedCPT")]
CONTRAST_LABEL = {"C1_semantic_group": "C1 semantic group",
                  "C2_specter_specific": "C2 SPECTER-specific",
                  "C3_stack_vs_tar": "C3 full stack vs TAR",
                  "C4_semantic_features_in_cal": "C4 semantic features in CAL",
                  "C5_semantic_start": "C5 semantic start in CAL"}
ENDPOINT_LABEL = {"ap": "AP", "depth_frac_95": "Depth@95", "frac_to_95": "Labels@95",
                  "recall_at_10pct": "Recall@10\\%"}


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-scores", default="outputs/ranking_scores.csv")
    ap.add_argument("--primary-nested", default="outputs/sigir2027/nested_stacking_v1")
    ap.add_argument("--primary-cal", default="outputs/sigir2027/cal_v1")
    ap.add_argument("--clef-nested", default="outputs/sigir2027/clef_nested_v2")
    ap.add_argument("--clef-cal", default="outputs/sigir2027/clef_cal_v1")
    ap.add_argument("--contrasts", default="outputs/sigir2027/contrasts_v2")
    ap.add_argument("--out", default="paper/SIGIR2027/generated")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    macros = {}

    # ---------- primary ----------
    ps = pd.read_csv(a.primary_scores)
    y = ps["is_relevant"].to_numpy()
    grid, ps["hybrid_equal"] = hybrid_grid(ps, y)
    lf_p = {lab: tm.evaluate(y, ps[c].fillna(0).to_numpy()) for c, lab in LABEL_FREE_PRIMARY}
    hs = lf_p["\\quad hand-set 0.65/0.10/0.25"]
    macros.update(GridN=len(grid), GridAPmin=f3(grid.ap.min()), GridAPmax=f3(grid.ap.max()),
                  GridDmin=pct(grid.d95.min()), GridDmax=pct(grid.d95.max()),
                  HandAPpctile=f"{100 * (grid.ap < hs['ap']).mean():.0f}",
                  HandDpctile=f"{100 * (grid.d95 > hs['depth_frac_at_95']).mean():.0f}")
    pm = pd.read_csv(Path(a.primary_nested) / "metrics_per_repeat.csv")
    pm = pm[pm["tar_mode"] == "nested"].groupby(["feature_set", "model"])
    p_mean, p_sd = pm.mean(numeric_only=True), pm.std(numeric_only=True)
    macros.update(PrimaryN=len(y), PrimaryPos=int(y.sum()),
                  PrimaryRepeats=int(pm["repeat"].nunique().max()))
    leg = pd.read_csv(Path(a.primary_nested) / "metrics_per_repeat.csv")
    g = leg[(leg.tar_mode == "global") & (leg.feature_set == "tar_lexical_semantic") & (leg.model == ET)]
    n0 = leg[(leg.tar_mode == "nested") & (leg.seed == 42) & (leg.feature_set == "tar_lexical_semantic") & (leg.model == ET)]
    macros.update(LeakAPGlobal=f3(g.ap.iloc[0]), LeakAPNested=f3(n0.ap.iloc[0]))
    sel = p_mean.loc[("tar_lexical_semantic", "nested_selected")]
    macros.update(SelectedAP=f3(sel.ap), SelectedAPsd=f3(p_sd.loc[("tar_lexical_semantic", "nested_selected")].ap))

    # ---------- CLEF ----------
    cm = pd.read_csv(Path(a.clef_nested) / "metrics_per_topic.csv")
    topic_mean = cm.groupby(["topic_id", "feature_set", "model"]).mean(numeric_only=True)
    c_macro = topic_mean.groupby(["feature_set", "model"]).mean()
    macros.update(ClefTopics=cm.topic_id.nunique(),
                  ClefRepeats=int(cm.loc[cm.repeat >= 0, "repeat"].nunique()),
                  ClefRecords=int(topic_mean.xs(("none", "tar_tfidf_logreg"), level=[1, 2])["n"].sum()),
                  ClefPos=int(topic_mean.xs(("none", "tar_tfidf_logreg"), level=[1, 2])["positives"].sum()))

    # ---------- CAL ----------
    pc = pd.read_csv(Path(a.primary_cal) / "cal_runs.csv")
    pc = pc[(pc.start == "ranking") & (pc.batch == 25)].groupby("features").mean(numeric_only=True)
    cc = pd.read_csv(Path(a.clef_cal) / "cal_per_topic.csv").groupby(["features", "start"]).mean(numeric_only=True)

    # ---------- Table: results by setting ----------
    L = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Primary review} & \\multicolumn{3}{c}{CLEF-TAR (macro)} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
         "Method & AP & P@100 & D@95 & AP & P@100 & D@95 \\\\", "\\midrule",
         "\\multicolumn{7}{@{}l}{\\emph{Label-free ranking (no labels)}} \\\\"]
    clef_lf = {lab: c_macro.loc[("label_free", c)] for c, lab in LABEL_FREE_CLEF}
    for lab in ["BM25", "TF-IDF", "MiniLM", "PubMedBERT", "SPECTER", "MedCPT",
                "Hybrid (equal weights)", "\\quad hand-set 0.65/0.10/0.25"]:
        p = lf_p.get(lab)
        c = clef_lf.get(lab)
        cells = [f3(p["ap"]), f3(p["p_at_100"]), pct(p["depth_frac_at_95"])] if p else ["--"] * 3
        cells += [f3(c["ap"]), f3(c["p_at_100"]), pct(c["depth_frac_at_95"])] if c is not None else ["--"] * 3
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    L.append("\\multicolumn{7}{@{}l}{\\emph{Supervised within-review ranking (5-fold, $\\approx$80\\% of labels)}} \\\\")
    for fs, m, lab in STACKS:
        pmn, psd, c = p_mean.loc[(fs, m)], p_sd.loc[(fs, m)], c_macro.loc[(fs, m)]
        L.append(f"{lab} & {f3(pmn.ap)}\\,{{\\scriptsize$\\pm${psd.ap:.3f}}} & {f3(pmn.p_at_100)} & "
                 f"{pct(pmn.depth_frac_at_95)} & {f3(c.ap)} & {f3(c.p_at_100)} & {pct(c.depth_frac_at_95)} \\\\")
    L += ["\\midrule",
          "\\multicolumn{7}{@{}l}{\\emph{Continuous active learning (labels revealed only when screened)}} \\\\",
          " & \\multicolumn{3}{c}{Recall@10\\% \\;/\\; L@95} & \\multicolumn{3}{c}{Recall@10\\% \\;/\\; L@95} \\\\"]
    for feat, lab in [("text", "CAL: text"), ("text+scores", "CAL: text + label-free scores")]:
        p = pc.loc[feat]
        c = cc.loc[(feat, "bm25_score")]
        L.append(f"{lab} & \\multicolumn{{3}}{{c}}{{{f3(p.recall_at_10pct_labels)} / {pct(p.frac_to_95_recall)}}} & "
                 f"\\multicolumn{{3}}{{c}}{{{f3(c.recall_at_10pct)} / {pct(c.frac_to_95)}}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_results.tex").write_text("\n".join(L) + "\n")

    # ---------- Table: contrasts ----------
    ct = pd.read_csv(Path(a.contrasts) / "contrasts.csv")
    L = ["\\begin{tabular}{@{}llrrrrc@{}}", "\\toprule",
         "Contrast & Endpoint & $\\Delta$ & 95\\% CI & $p$ & $p_\\text{Holm}$ & W/T/L \\\\", "\\midrule"]
    for ds, title in [("primary", "Primary review (records; mean over repeats)"),
                      ("clef", f"CLEF-TAR supervised ({macros['ClefTopics']} topics)"),
                      ("clef_cal", f"CLEF-TAR CAL ({macros['ClefTopics']} topics)")]:
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for _, r in ct[ct.dataset == ds].iterrows():
            scale = 100 if r.endpoint != "ap" else 1
            fmt = (lambda v: f"{v * scale:+.1f}") if scale == 100 else (lambda v: f"{v:+.3f}")
            wtl = "--" if pd.isna(r.get("wins")) else f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}"
            L.append(f"{CONTRAST_LABEL[r.contrast]} & {ENDPOINT_LABEL[r.endpoint]} & {fmt(r.delta)} & "
                     f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}] & {pfmt(r.p)} & {pfmt(r.p_holm)} & {wtl} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_contrasts.tex").write_text("\n".join(L) + "\n")
    for _, r in ct.iterrows():
        key = (r.dataset + r.contrast.split("_")[0] + r.endpoint).replace("_", "")
        for d, w in zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five",
                                         "Six", "Seven", "Eight", "Nine"]):
            key = key.replace(d, w)  # LaTeX macro names are letters only
        macros[f"{key}Delta"] = f"{r.delta:+.3f}" if r.endpoint == "ap" else f"{100 * r.delta:+.1f}"
        macros[f"{key}P"] = pfmt(r.p)
        macros[f"{key}Holm"] = pfmt(r.p_holm)
        if not pd.isna(r.get("wins")):
            macros[f"{key}WTL"] = f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}"

    # disagreement count (C1, CLEF)
    pt = pd.read_csv(Path(a.contrasts) / "clef_per_topic_deltas.csv", index_col=0)
    macros["DisagreeCOne"] = int(pt["C1_semantic_group:disagree"].sum())
    macros["DisagreeCThree"] = int(pt["C3_stack_vs_tar:disagree"].sum())
    macros["DisagreeClearCOne"] = int(pt["C1_semantic_group:disagree_clear"].sum())
    macros["DisagreeClearCThree"] = int(pt["C3_stack_vs_tar:disagree_clear"].sum())
    pos = topic_mean.xs(("none", "tar_tfidf_logreg"), level=[1, 2])["positives"]
    small = pos[pos <= 10].index
    c1d = 100 * pt["C1_semantic_group:depth_frac_95"]
    macros.update(SmallRTopics=len(small), SmallRMax=int(pos[small].max()),
                  CloneDepthMedian=f"{c1d.median():+.1f}",
                  CloneDepthMeanLarge=f"{c1d.drop(small).mean():+.1f}",
                  CloneDepthSmall=", ".join(f"{v:+.0f}" for v in c1d[small].sort_values()))

    # ---------- Figure: per-topic dAP vs d-depth ----------
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.1), sharey=True)
    for ax, c, title in [(axes[0], "C1_semantic_group", "C1: + semantic group"),
                         (axes[1], "C3_stack_vs_tar", "C3: full stack vs TAR")]:
        x, yv = pt[f"{c}:ap"], 100 * pt[f"{c}:depth_frac_95"]
        fav = (x > 0) & (yv < 0)
        unf = (x < 0) & (yv > 0)
        col = np.where(fav, "#1b7837", np.where(unf, "#b2182b", "#7f7f7f"))
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(0, color="k", lw=0.6)
        ax.scatter(x, yv, c=col, s=18, zorder=3)
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("$\\Delta$AP", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.text(0.97, 0.04, "better on both", transform=ax.transAxes, ha="right", fontsize=5.5, color="#1b7837")
    axes[0].set_ylabel("$\\Delta$D@95 (pp of pool)", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_ap_vs_depth.pdf")
    plt.close(fig)

    # ---------- Table: per-topic CLEF (TAR vs full stack) ----------
    tar = topic_mean.xs(("none", "tar_tfidf_logreg"), level=[1, 2])
    full = topic_mean.xs(("tar_lexical_semantic", ET), level=[1, 2])
    lex = topic_mean.xs(("tar_lexical", ET), level=[1, 2])
    L = ["\\begin{tabular}{@{}lrrrrrrrr@{}}", "\\toprule",
         " & & & \\multicolumn{3}{c}{AP} & \\multicolumn{3}{c}{D@95 (\\%)} \\\\",
         "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}",
         "Topic & $|D|$ & $R$ & TAR & +lex & +lex+sem & TAR & +lex & +lex+sem \\\\", "\\midrule"]
    for t in tar.sort_values("n").index:
        L.append(f"{t} & {int(tar.loc[t, 'n']):,} & {int(tar.loc[t, 'positives'])} & "
                 f"{f3(tar.loc[t, 'ap'])} & {f3(lex.loc[t, 'ap'])} & {f3(full.loc[t, 'ap'])} & "
                 f"{pct(tar.loc[t, 'depth_frac_at_95'])} & {pct(lex.loc[t, 'depth_frac_at_95'])} & "
                 f"{pct(full.loc[t, 'depth_frac_at_95'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_clef_topics.tex").write_text("\n".join(L) + "\n")
    d_ap = full["ap"] - lex["ap"]
    d_dp = 100 * (full["depth_frac_at_95"] - lex["depth_frac_at_95"])
    down = (d_ap < 0) & (d_dp < 0)  # AP worse, depth better
    up = (d_ap > 0) & (d_dp > 0)      # AP better, depth worse
    a_t = d_dp[down].idxmin() if down.any() else None
    b_t = d_dp[up].idxmax() if up.any() else None
    macros.update(NTopicsAPdownDepthDown=int(down.sum()), NTopicsAPupDepthUp=int(up.sum()),
                  ExDownTopic=a_t or "none", ExDownAP=f"{d_ap[a_t]:+.3f}" if a_t else "",
                  ExDownDepth=f"{d_dp[a_t]:+.1f}" if a_t else "",
                  ExUpTopic=b_t or "none", ExUpAP=f"{d_ap[b_t]:+.3f}" if b_t else "",
                  ExUpDepth=f"{d_dp[b_t]:+.1f}" if b_t else "")

    # ---------- Figure: CAL curves ----------
    cur = pd.read_csv(Path(a.clef_cal) / "cal_curves.csv.gz")
    grid = np.linspace(0, 0.5, 101)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    style = {("text", "bm25_score"): ("#2166ac", "-"), ("text", "specter_score"): ("#2166ac", "--"),
             ("text+scores", "bm25_score"): ("#b2182b", "-"), ("text+scores", "specter_score"): ("#b2182b", "--")}
    for (f, st), g in cur.groupby(["features", "start"]):
        rec = np.mean([np.interp(grid, t.frac_labelled, t.recall, left=0) for _, t in g.groupby("topic_id")], axis=0)
        ax.plot(100 * grid, rec, color=style[(f, st)][0], ls=style[(f, st)][1], lw=1.2,
                label=f"{'text' if f == 'text' else 'text+scores'}, {st.split('_')[0].upper()} start")
    ax.set_xlabel("Records labelled (% of topic)", fontsize=7)
    ax.set_ylabel("Macro recall", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_cal_curves.pdf")
    plt.close(fig)

    # ---------- macros ----------
    for feat in ["text", "text+scores"]:
        k = "Text" if feat == "text" else "TextScores"
        macros[f"PrimCal{k}NinetyFive"] = pct(pc.loc[feat].frac_to_95_recall)
        macros[f"PrimCal{k}Ninety"] = pct(pc.loc[feat].frac_to_90_recall)
        macros[f"ClefCal{k}NinetyFive"] = pct(cc.loc[(feat, "bm25_score")].frac_to_95)
    for fs, m, _ in STACKS:
        k = "".join(w.capitalize() for w in fs.split("_"))
        macros[f"P{k}AP"] = f3(p_mean.loc[(fs, m)].ap)
        macros[f"P{k}Dninetyfive"] = pct(p_mean.loc[(fs, m)].depth_frac_at_95)
        macros[f"C{k}AP"] = f3(c_macro.loc[(fs, m)].ap)
        macros[f"C{k}Dninetyfive"] = pct(c_macro.loc[(fs, m)].depth_frac_at_95)
    tex = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items()))
    (out / "macros.tex").write_text(tex + "\n")
    print(f"Wrote {out} ({len(macros)} macros)")


if __name__ == "__main__":
    main()
