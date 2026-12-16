"""
14: re-fetch titles/abstracts for the released primary-review record list.

The data release (data_release/primary_review.csv) has identifiers, labels and
label-free scores but no publisher abstracts. This script rebuilds the text:
PubMed E-utilities for records with a PMID, OpenAlex (by DOI) otherwise.
Re-fetched text can differ slightly from the Covidence export used in the
paper, so TAR-based results may differ in the third decimal.

Example:
  python src/14_fetch_abstracts.py --release data_release/primary_review.csv \
      --out data_release/primary_review_text.csv
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

UA = {"User-Agent": "specter-triage-artifact/1.0"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def pubmed(pmids):
    out = {}
    for i in range(0, len(pmids), 200):
        q = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids[i:i + 200]),
                                    "retmode": "xml", "tool": "specter-triage-artifact"})
        root = ET.fromstring(get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{q}"))
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext(".//PMID")
            title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
            abstract = " ".join("".join(t.itertext()) for t in art.iter("AbstractText"))
            out[pmid] = (title, abstract)
        time.sleep(0.4)  # NCBI: <= 3 requests/s without an API key
    return out


def openalex(doi):
    m = json.loads(get("https://api.openalex.org/works/doi:" + urllib.parse.quote(doi)))
    inv = m.get("abstract_inverted_index") or {}
    words = sorted((p, w) for w, ps in inv.items() for p in ps)
    return m.get("title") or "", " ".join(w for _, w in words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rel = pd.read_csv(a.release, dtype={"pmid": str})
    pm = pubmed(rel["pmid"].dropna().tolist())
    rows = []
    for r in rel.itertuples():
        title, abstract, source = r.title, "", "none"
        if isinstance(r.pmid, str) and r.pmid in pm:
            title, abstract = pm[r.pmid]
            source = "pubmed"
        elif isinstance(r.doi, str):
            try:
                title, abstract = openalex(r.doi)
                source = "openalex"
            except Exception as e:  # keep going; report the miss
                source = f"failed: {type(e).__name__}"
            time.sleep(0.1)
        rows.append({"record_id": r.record_id, "title": title, "abstract": abstract, "source": source})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out["source"].str.split(":").str[0].value_counts().to_string())
    print(f"with abstract: {(out['abstract'].str.len() > 0).sum()} / {len(out)}")


if __name__ == "__main__":
    main()
