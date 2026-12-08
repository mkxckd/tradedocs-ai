"""Checks that the in-browser demo (static/backend.js) answers exactly like the Python pipeline.

Runs every evaluation question (plus the UI's example questions) through both, and compares the answer text,
retrieved and cited documents, refusals and evidence coverage. Needs Node.js and docs/demo-data.json
(python scripts/export_static_demo.py).  Run:  python scripts/check_static_parity.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.pipeline import answer_question  # noqa: E402

EXAMPLES = [
    "Why am I getting HTTP 429 errors?", "How long do access tokens last?",
    "Compare the current Orders rate limit with the previous version.",
    "I lost my phone with my authenticator app. How do I get back in?",
    "What caused the April 2025 latency incident?", "Can I stake crypto on TradeFlow?", "429", "2fa reset",
]

NODE = r"""
const fs = require("fs");
require(process.argv[1]);
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const questions = JSON.parse(fs.readFileSync(0, "utf8"));
const backend = globalThis.TradeDocsBackend.create(data);
const out = questions.map((q) => {
  const r = backend.answerQuestion(q);
  return { answer: r.answer, insufficient: r.insufficient, evidence: r.evidence.map((h) => h.document.document_id),
           retrieved: r.retrieved.map((h) => h.document.document_id), coverage: r.coverage, intent: r.intent };
});
process.stdout.write(JSON.stringify(out));
"""


def main() -> int:
    cases = json.loads((ROOT / "data" / "evaluation" / "cases.json").read_text())
    questions = [c["question"] for c in cases] + EXAMPLES
    expected = []
    for q in questions:
        r = answer_question(q, use_llm=False)
        expected.append({"answer": r.answer, "insufficient": r.insufficient, "evidence": [h.document.document_id for h in r.evidence],
                         "retrieved": [h.document.document_id for h in r.retrieved], "coverage": r.coverage, "intent": r.intent})
    proc = subprocess.run(["node", "-e", NODE, str(ROOT / "static" / "backend.js"), str(ROOT / "docs" / "demo-data.json")],
                          input=json.dumps(questions), capture_output=True, text=True, check=True)
    actual = json.loads(proc.stdout)
    mismatches = 0
    for q, e, a in zip(questions, expected, actual):
        problems = [k for k in ("answer", "insufficient", "evidence", "retrieved", "intent") if e[k] != a[k]]
        if abs(e["coverage"] - a["coverage"]) > 1e-6:
            problems.append("coverage")
        if problems:
            mismatches += 1
            print(f"MISMATCH {problems}: {q}")
            for k in problems:
                print(f"   python: {e[k]}\n   js:     {a[k]}")
    print(f"{len(questions) - mismatches}/{len(questions)} questions identical")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
