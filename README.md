# Anonymous artifact: semantic signals, AP and workload in screening prioritisation

Code, tests, analysis plan and aggregate outputs for the anonymous SIGIR 2027 submission.

- Setup: `pip install -r requirements.txt` (Python 3.14).
- Tests: `python -m unittest discover tests`.
- Revision pipeline and expected outputs: `docs/reproducibility_guide.md`, Part 1b.
- Pre-specified analysis: `docs/sigir2027_analysis_plan.md`.
- Aggregate results: `outputs/sigir2027/` (per-record held-out score files are omitted
  for size; regenerate them with the documented commands).

Data: CLEF-TAR 2017 is public (the steps 6b-6d scripts download it). The primary review is
released as `data_release/primary_review.csv`: record id, PMID/DOI, title, year, journal, the
three-level screening decision, the binary relevance label and all label-free scores. Abstracts
are publisher text and are not redistributed. Rebuild them with
`python src/14_fetch_abstracts.py --release data_release/primary_review.csv --out data_release/primary_review_text.csv`.
Re-fetched text can differ slightly from the export used in the paper.
