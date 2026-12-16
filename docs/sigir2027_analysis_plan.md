# SIGIR 2027 revision: analysis plan

Written 2026-12-16, before the full runs below finished. Disclosure: single-split smoke
runs (primary seed 42; CLEF topics CD007427 and CD010771) were inspected while
debugging the drivers. No contrast, endpoint or test was changed after that.

## Settings (kept separate in every table)
| Setting | Labels used | Driver |
|---|---|---|
| Label-free ranking | none (query/protocol text only) | `04`, `05`, `05b`, `05d` |
| Supervised within-review ranking | ~80% of the review's labels per outer fold | `05h` (primary), `06e` (CLEF, per topic) |
| Sequential feedback (CAL) | only labels of records already screened | `05i` |
No transfer to unseen topics is evaluated. Per-topic CV is not transfer.

## Questions, contrasts, endpoints
Pre-specified model: legacy 05c ExtraTrees pipeline (the BIBM headline model). Logistic
regression and inner-CV-selected models are reported descriptively.

| ID | Question | Contrast (A − B, same splits) |
|---|---|---|
| C1 | Does the semantic feature group add value beyond TAR + lexical? | `tar_lexical_semantic` − `tar_lexical` |
| C2 | Is any gain specific to SPECTER? | `tar_lexical_semantic` − `tar_lexical_semantic_minus_specter` |
| C3 | Does the stack beat TF-IDF+LR TAR alone? | `tar_lexical_semantic` − `tar_tfidf_logreg` |

Endpoints: **AP** (ranking quality, higher is better) and **depth fraction at 95% recall**
(workload, lower is better; depth@r = shortest prefix with ceil(r·P) positives, see
`src/triage_metrics.py`). P@100 and depth@90 are descriptive. "Favourable" means
ΔAP > 0 and Δdepth < 0.

## Inference
- Primary review (one review, 2,231 records, 120 positives): 10 repeats of stratified
  5-fold outer CV (seeds 42–51). For each repeat, the pooled held-out scores give one
  ranking per method. Uncertainty: paired bootstrap over records, stratified by label
  (2,000 resamples). In each resample the difference is averaged over repeats. Percentile
  95% CI; two-sided p = 2·min(P(Δ≤0), P(Δ≥0)). This conditions on the fitted models
  and the single review; it is not evidence about other reviews.
- CLEF-TAR 2017 (topics with ≥5 positives and ≥5 negatives after within-topic PMID
  dedup): the unit is the topic. Per-topic paired differences, mean and median, 95%
  bootstrap CI over topics, two-sided Wilcoxon signed-rank test. Wins/ties/losses with
  ties at |ΔAP| < 0.005 or |Δdepth fraction| < 0.005.
- Multiplicity: Holm across the 6 tests (C1–C3 × 2 endpoints) within each dataset.
- Count topics where AP and depth@95 disagree in sign (favourable on one endpoint only).
- Descriptive, not inferential: leakage magnitude (legacy `global` vs `nested`, seed
  42); feature importance; inner-CV model selection frequencies.

## CAL (sequential feedback)
Recall at 5/10/20/30/50% of records labelled, mean ± SD over 10 seeds, per batch size
and start (label-free ranking vs random). Labels-to-90/95/100% recall are retrospective
(they assume the known total) and are not a stopping rule.

## Addendum (2026-12-16, before running): CLEF repeats and CLEF CAL
- `06e` is rerun with 3 repeats (seeds 42–44) into `outputs/sigir2027/clef_nested_v2`. Per-topic
  metrics are averaged over repeats before the topic-level tests above. Supervised-stack results
  in the paper come from v2; v1 (seed 42 only) is kept.
- CLEF CAL (`06f`): BMI-style continuous active learning per eligible topic. Batch size starts
  at 25 and grows by ceil(b/10) per round (Cormack & Grossman). The classifier is TF-IDF + LR,
  refitted on screened labels only. 2×2 design:
  features {text, text + label-free scores (keyword, BM25, TF-IDF, MiniLM, SPECTER, MedCPT)} ×
  start ranking {BM25 (lexical), SPECTER (semantic)}. One seed (only tie-breaking is random).
  The simulation stops once every positive is found (bookkeeping only; it never influences picks).
  - C4 (semantic features in CAL): text+scores − text, BM25 start.
  - C5 (semantic start): SPECTER start − BM25 start, text features.
  Endpoints: fraction labelled to reach 95% recall (retrospective, lower is better) and recall
  after 10% of the topic is labelled (higher is better). Unit: topic. Two-sided Wilcoxon, Holm over
  the 4 tests.
