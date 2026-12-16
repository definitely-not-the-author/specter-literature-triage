from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib")))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


RANKINGS_DIR = Path("outputs/rankings")
SCORES_PATH = Path("outputs/ranking_scores_with_learned_reranker.csv")
TABLE_DIR = Path("outputs/tables")
FIGURE_DIR = Path("outputs/figures")

SCREENING_EFFICIENCY_TABLE = TABLE_DIR / "table_screening_efficiency.csv"
RECOVERY_DEPTH_TABLE = TABLE_DIR / "table_recovery_depth.csv"

CUMULATIVE_FIGURE = FIGURE_DIR / "cumulative_relevant_retrieval.png"
ENRICHMENT_FIGURE = FIGURE_DIR / "enrichment_at_k.png"
AP_RANK90_FIGURE = FIGURE_DIR / "ap_rank90_tradeoff"


METHOD_FILES = {
    "keyword": RANKINGS_DIR / "ranking_keyword.csv",
    "tfidf": RANKINGS_DIR / "ranking_tfidf.csv",
    "bm25": RANKINGS_DIR / "ranking_bm25.csv",
    "minilm": RANKINGS_DIR / "ranking_minilm.csv",
    "pubmedbert": RANKINGS_DIR / "ranking_pubmedbert.csv",
    "specter": RANKINGS_DIR / "ranking_specter.csv",
    "specter_hybrid": RANKINGS_DIR / "ranking_specter_hybrid.csv",
}

SCORE_METHODS = {
    "tar_tfidf_logreg": "tar_tfidf_logreg_score",
    "tar_augmented_extratrees": "learned_extratrees_specter_triage_oof_score",
}


METHOD_LABELS = {
    "keyword": "Keyword",
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "minilm": "MiniLM",
    "pubmedbert": "PubMedBERT",
    "specter": "SPECTER",
    "specter_hybrid": "SPECTER-hybrid",
    "tar_tfidf_logreg": "TAR TF-IDF+LogReg",
    "tar_augmented_extratrees": "TAR-Augmented ExtraTrees",
}

METHOD_GROUPS = {
    "keyword": "Standalone retrieval",
    "tfidf": "Standalone retrieval",
    "bm25": "Standalone retrieval",
    "minilm": "Standalone retrieval",
    "pubmedbert": "Standalone retrieval",
    "specter": "Standalone retrieval",
    "specter_hybrid": "Manual hybrid",
    "tar_tfidf_logreg": "Supervised TAR",
    "tar_augmented_extratrees": "TAR-augmented",
}

GROUP_STYLE = {
    "Learned reranker": "#1f77b4",
    "Manual hybrid": "#ff7f0e",
    "Standalone retrieval": "#7f7f7f",
    "Supervised TAR": "#8c564b",
    "TAR-augmented": "#e377c2",
}

TRADEOFF_GROUP_LABELS = {
    "keyword": "Standalone retrieval",
    "tfidf": "Standalone retrieval",
    "bm25": "Standalone retrieval",
    "minilm": "Learned reranker",
    "pubmedbert": "Learned reranker",
    "specter": "Learned reranker",
    "specter_hybrid": "Manual hybrid",
    "tar_tfidf_logreg": "Supervised TAR",
    "tar_augmented_extratrees": "TAR-augmented",
}

TRADEOFF_LABEL_OFFSETS = {
    "keyword": (8, 1),
    "tfidf": (0, 8),
    "bm25": (0, -10),
    "minilm": (8, 1),
    "pubmedbert": (8, 7),
    "specter": (8, 1),
    "specter_hybrid": (8, -9),
    "tar_tfidf_logreg": (8, -10),
    "tar_augmented_extratrees": (8, 7),
}

TRADEOFF_LABEL_ALIGN = {
    "tfidf": {"ha": "center", "va": "bottom"},
    "bm25": {"ha": "center", "va": "top"},
}


K_VALUES = [10, 25, 50, 100, 200]
RECALL_TARGETS = [0.25, 0.50, 0.75, 0.90]


def load_rankings():
    rankings = {}

    for method, path in METHOD_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing ranking file for {method}: {path}")

        df = pd.read_csv(path)
        required_cols = ["rank", "record_id", "is_relevant", "score"]

        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"{method} missing required columns: {missing}")

        df = df.sort_values("rank").reset_index(drop=True)
        df["is_relevant"] = df["is_relevant"].astype(int)
        rankings[method] = df

    if SCORES_PATH.exists():
        score_df = pd.read_csv(SCORES_PATH)
        for method, col in SCORE_METHODS.items():
            if col not in score_df.columns:
                continue
            ranked = score_df.copy()
            ranked["score"] = ranked[col].fillna(0)
            ranked = ranked.sort_values("score", ascending=False).reset_index(drop=True)
            ranked["rank"] = np.arange(1, len(ranked) + 1)
            ranked["is_relevant"] = ranked["is_relevant"].astype(int)
            rankings[method] = ranked

    return rankings


def find_rank_for_recall(cumulative_relevant, total_relevant, target_recall):
    target_count = int(np.ceil(total_relevant * target_recall))

    positions = np.where(cumulative_relevant >= target_count)[0]

    if len(positions) == 0:
        return None

    # ranks are 1-indexed
    return int(positions[0] + 1)


def create_screening_efficiency_table(rankings):
    first_method = next(iter(rankings))
    n_records = len(rankings[first_method])
    total_relevant = int(rankings[first_method]["is_relevant"].sum())
    dataset_prevalence = total_relevant / n_records

    rows = []

    for method, df in rankings.items():
        relevance = df["is_relevant"].to_numpy()
        cumulative_relevant = np.cumsum(relevance)

        row = {
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "n_records": n_records,
            "total_relevant": total_relevant,
            "dataset_prevalence": dataset_prevalence,
        }

        for k in K_VALUES:
            relevant_at_k = int(cumulative_relevant[k - 1])
            precision_at_k = relevant_at_k / k
            recall_at_k = relevant_at_k / total_relevant
            screening_fraction_at_k = k / n_records
            enrichment_at_k = precision_at_k / dataset_prevalence

            row[f"relevant_at_{k}"] = relevant_at_k
            row[f"precision_at_{k}"] = precision_at_k
            row[f"recall_at_{k}"] = recall_at_k
            row[f"screening_fraction_at_{k}"] = screening_fraction_at_k
            row[f"enrichment_at_{k}"] = enrichment_at_k

        rows.append(row)

    table = pd.DataFrame(rows)

    # Helpful compact columns for the paper's main screening-efficiency table.
    compact_cols = [
        "method_label",
        "relevant_at_100",
        "recall_at_100",
        "precision_at_100",
        "screening_fraction_at_100",
        "enrichment_at_100",
        "relevant_at_200",
        "recall_at_200",
        "precision_at_200",
        "enrichment_at_200",
    ]

    compact = table[compact_cols].copy()

    rounding_cols = [
        "recall_at_100",
        "precision_at_100",
        "screening_fraction_at_100",
        "enrichment_at_100",
        "recall_at_200",
        "precision_at_200",
        "enrichment_at_200",
    ]

    for col in rounding_cols:
        compact[col] = compact[col].round(3)

    return table, compact


def create_recovery_depth_table(rankings):
    first_method = next(iter(rankings))
    n_records = len(rankings[first_method])
    total_relevant = int(rankings[first_method]["is_relevant"].sum())

    rows = []

    for method, df in rankings.items():
        relevance = df["is_relevant"].to_numpy()
        cumulative_relevant = np.cumsum(relevance)

        row = {
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
        }

        for target in RECALL_TARGETS:
            rank_needed = find_rank_for_recall(
                cumulative_relevant=cumulative_relevant,
                total_relevant=total_relevant,
                target_recall=target,
            )

            target_pct = int(target * 100)
            row[f"rank_for_{target_pct}_recall"] = rank_needed

            if rank_needed is None:
                row[f"screening_fraction_for_{target_pct}_recall"] = None
            else:
                row[f"screening_fraction_for_{target_pct}_recall"] = rank_needed / n_records

        rows.append(row)

    table = pd.DataFrame(rows)

    for target in RECALL_TARGETS:
        target_pct = int(target * 100)
        fraction_col = f"screening_fraction_for_{target_pct}_recall"
        if fraction_col in table.columns:
            table[fraction_col] = table[fraction_col].round(3)

    return table


def plot_cumulative_retrieval(rankings):
    plt.figure(figsize=(8, 5))

    for method, df in rankings.items():
        relevance = df["is_relevant"].to_numpy()
        cumulative_relevant = np.cumsum(relevance)

        plt.plot(
            np.arange(1, len(cumulative_relevant) + 1),
            cumulative_relevant,
            label=METHOD_LABELS.get(method, method),
        )

    plt.xlabel("Number of records screened")
    plt.ylabel("Included studies retrieved")
    plt.title("Cumulative retrieval of included studies by ranking method")
    plt.xlim(0, 250)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CUMULATIVE_FIGURE, dpi=300)
    plt.close()

    print(f"Saved: {CUMULATIVE_FIGURE}")


def plot_enrichment_at_k(full_efficiency_table):
    plt.figure(figsize=(8, 5))

    for _, row in full_efficiency_table.iterrows():
        method_label = row["method_label"]
        enrichments = [row[f"enrichment_at_{k}"] for k in K_VALUES]

        plt.plot(K_VALUES, enrichments, marker="o", label=method_label)

    plt.xlabel("Top-k ranked records")
    plt.ylabel("Enrichment over dataset prevalence")
    plt.title("Enrichment of included studies among top-ranked records")
    plt.xticks(K_VALUES)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ENRICHMENT_FIGURE, dpi=300)
    plt.close()

    print(f"Saved: {ENRICHMENT_FIGURE}")


def plot_ap_rank90_tradeoff(recovery_depth):
    """Plot ranking quality against 90%-recall screening workload."""
    metrics_path = TABLE_DIR / "table_ranking_metrics.csv"
    if not metrics_path.exists():
        print(f"Skipping AP/Rank@90 trade-off plot. Missing: {metrics_path}")
        return

    metrics = pd.read_csv(metrics_path)
    plot_df = recovery_depth.merge(
        metrics[["method", "average_precision"]],
        left_on="method_label",
        right_on="method",
        how="left",
        suffixes=("", "_metrics"),
    )
    plot_df["average_precision"] = plot_df["average_precision"].astype(float)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    for _, row in plot_df.iterrows():
        method = row["method"]
        label = row["method_label"]
        rank90 = row["rank_for_90_recall"]
        ap = row["average_precision"]
        group = TRADEOFF_GROUP_LABELS.get(method, METHOD_GROUPS.get(method, "Standalone retrieval"))
        color = GROUP_STYLE[group]

        ax.scatter(
            rank90,
            ap,
            s=92,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
            zorder=3,
        )

        offset = TRADEOFF_LABEL_OFFSETS.get(method, (8, 0))
        align = TRADEOFF_LABEL_ALIGN.get(method, {"ha": "left", "va": "center"})
        ax.annotate(
            label,
            xy=(rank90, ap),
            xytext=offset,
            textcoords="offset points",
            ha=align["ha"],
            va=align["va"],
            fontsize=7.4,
            color="#303030",
            zorder=4,
            clip_on=False,
        )

    ax.set_title("Trade-off between ranking quality and screening workload", loc="left")
    ax.set_xlabel("Records screened to reach 90% recall (lower is better)")
    ax.set_ylabel("Average precision (higher is better)")
    ax.set_xlim(1040, 190)
    ax.set_ylim(0.19, 0.71)
    ax.grid(True, color="#DADCE0", linewidth=0.8, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=GROUP_STYLE[group],
            markeredgecolor="white",
            label=group,
        )
        for group in [
            "Learned reranker",
            "Manual hybrid",
            "Standalone retrieval",
            "Supervised TAR",
            "TAR-augmented",
        ]
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="lower right",
        title="Legend",
        fontsize=7.5,
        title_fontsize=8.0,
        frameon=True,
        facecolor="white",
        edgecolor="#BDBDBD",
        framealpha=1.0,
        borderpad=0.6,
        labelspacing=0.35,
        handletextpad=0.6,
    )
    legend.get_frame().set_linewidth(0.8)
    fig.tight_layout()

    for ext in ("png", "pdf"):
        path = AP_RANK90_FIGURE.with_suffix(f".{ext}")
        fig.savefig(path, dpi=600 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    rankings = load_rankings()

    full_efficiency, compact_efficiency = create_screening_efficiency_table(rankings)
    recovery_depth = create_recovery_depth_table(rankings)

    full_efficiency.to_csv(TABLE_DIR / "table_screening_efficiency_full.csv", index=False)
    compact_efficiency.to_csv(SCREENING_EFFICIENCY_TABLE, index=False)
    recovery_depth.to_csv(RECOVERY_DEPTH_TABLE, index=False)

    print(f"Saved: {TABLE_DIR / 'table_screening_efficiency_full.csv'}")
    print(f"Saved: {SCREENING_EFFICIENCY_TABLE}")
    print(f"Saved: {RECOVERY_DEPTH_TABLE}")

    print("\nScreening efficiency table:")
    print(compact_efficiency.to_string(index=False))

    print("\nRecovery depth table:")
    print(recovery_depth.to_string(index=False))

    plot_cumulative_retrieval(rankings)
    plot_enrichment_at_k(full_efficiency)
    plot_ap_rank90_tradeoff(recovery_depth)


if __name__ == "__main__":
    main()
