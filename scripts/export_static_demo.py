"""Builds the static, browser-only demo in docs/ (served by GitHub Pages).

The demo runs the real retrieval and grounding logic in the browser (static/backend.js is a line-by-line
port of text.py, retrieval.py, grounding.py and pipeline.py). This script exports what the browser cannot
compute itself: the fitted TF-IDF vocabulary and the LSA (truncated SVD) projection, the sentence-level
version comparisons and the last measured evaluation. It then copies the frontend into docs/ and points it
at the in-browser backend instead of the FastAPI server.

Run from the repo root:  python scripts/export_static_demo.py
Check parity with the Python pipeline:  node scripts/check_static_parity.mjs
"""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.corpus import load_corpus, versions_of  # noqa: E402
from app import grounding  # noqa: E402
from app.retrieval import default_retriever  # noqa: E402
from app.text import STOPWORDS, sentences  # noqa: E402

DOCS = ROOT / "docs"
FRONTEND = ROOT / "frontend"
STATIC = ROOT / "static"


def compare(document_id: str, other_id: str) -> dict:
    """Same sentence-level diff as GET /documents/{id}/compare/{other} in backend/app/main.py."""
    import difflib
    docs = {d.document_id: d for d in load_corpus()}
    old, new = sorted((docs[document_id], docs[other_id]), key=lambda d: d.date)
    a, b = sentences(old.content), sentences(new.content)
    changes = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            changes += [{"op": "same", "text": t} for t in a[i1:i2]]
        else:
            changes += [{"op": "removed", "text": t} for t in a[i1:i2]]
            changes += [{"op": "added", "text": t} for t in b[j1:j2]]
    return {"older": old.to_dict(), "newer": new.to_dict(), "changes": changes}


def rounded(values, digits=7):
    return [round(float(v), digits) for v in values]


def export_data() -> dict:
    retriever = default_retriever()
    vocab = retriever.vectorizer.vocabulary_
    terms = sorted(vocab, key=vocab.get)
    corpus = load_corpus()
    comparisons = {}
    for doc in corpus:
        for other in versions_of(doc.family, corpus):
            if other.document_id != doc.document_id:
                comparisons[f"{doc.document_id}|{other.document_id}"] = compare(doc.document_id, other.document_id)
    results_path = ROOT / "data" / "evaluation" / "results.json"
    return {
        "corpus": [d.to_dict() for d in corpus],
        "lsa": {
            "terms": terms,
            "idf": rounded(retriever.vectorizer.idf_),
            "components": [rounded(row) for row in retriever.svd.components_],
            "doc_vectors": [rounded(row) for row in retriever.doc_vectors],
        },
        "stopwords": sorted(STOPWORDS),
        "grounding": {
            "coverage_threshold": grounding.COVERAGE_THRESHOLD,
            "evidence_relative_score": grounding.EVIDENCE_RELATIVE_SCORE,
            "max_evidence": grounding.MAX_EVIDENCE,
            "refusal": grounding.REFUSAL,
        },
        "comparisons": comparisons,
        "evaluation": json.loads(results_path.read_text()) if results_path.exists() else None,
    }


def copy_frontend():
    DOCS.mkdir(exist_ok=True)
    for name in ("app.js", "dashboard.js", "style.css"):
        shutil.copy(FRONTEND / name, DOCS / name)
    shutil.copy(STATIC / "backend.js", DOCS / "backend.js")
    banner = ('<p class="demo-banner">Live demo: the retrieval, grounding and extractive answers run in your browser. '
              'No LLM is called here; <a href="https://github.com/mkxckd/tradedocs-ai">see the repo</a> to run the full API.</p>')
    for name in ("index.html", "dashboard.html"):
        html = (FRONTEND / name).read_text()
        # Project pages live under /tradedocs-ai/, so root-relative links must become relative.
        html = html.replace('href="/dashboard.html"', 'href="dashboard.html"').replace('href="/"', 'href="index.html"')
        script = re.search(r'<script src="(app|dashboard)\.js"></script>', html).group(0)
        html = html.replace(script, f'<script src="backend.js"></script>\n{script}')
        html = html.replace("<body>", f"<body>\n{banner}", 1)
        html = html.replace("</head>", "<style>.demo-banner{position:fixed;top:10px;left:50%;transform:translateX(-50%);z-index:50;"
                                       "max-width:min(560px,52vw);margin:0;padding:.35rem .9rem;border-radius:999px;font:12px/1.35 system-ui,sans-serif;"
                                       "background:#fff4d6;color:#3d3420;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,.12)}"
                                       ".demo-banner a{color:inherit}@media (max-width:900px){.demo-banner{display:none}}</style>\n</head>", 1)
        (DOCS / name).write_text(html)


def main():
    data = export_data()
    DOCS.mkdir(exist_ok=True)
    (DOCS / "demo-data.json").write_text(json.dumps(data, separators=(",", ":")))
    copy_frontend()
    print(f"docs/demo-data.json: {len(data['corpus'])} documents, {len(data['lsa']['terms'])} terms, "
          f"{len(data['comparisons'])} comparisons")


if __name__ == "__main__":
    main()
