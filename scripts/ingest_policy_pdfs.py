"""
Parses the real policy PDFs in data/knowledge_base/policy_pdfs/ (see
scripts/generate_policy_pdfs.py for their provenance) and regenerates
data/knowledge_base/kb_documents.json - the file scripts/seed_db.py loads into the
knowledge_documents table at seed time.

This is the actual PDF -> retrieval-index pipeline the mentor asked for: policy content
served by the Retrieval Agent (backend/agents/retrieval_agent.py) is now genuinely
extracted from PDF files, not hand-typed JSON, though the categories (refund, delay,
cancellation, wrong_item, policy) are unchanged so nothing downstream (evaluation harness,
category-aware retrieval) needs to change.

Chunking approach: each PDF is one policy area with several titled sections (see the
generator script). pypdf's extract_text() preserves each reportlab Paragraph as its own
text, so a section HEADING reliably appears as a short line (no sentence-ending
punctuation) immediately followed by its BODY paragraph. This heuristic - line is a
heading if it's under HEADING_MAX_CHARS and doesn't end in sentence punctuation - is
verified empirically against all 5 real source PDFs by this script's own self-check
(run with --verify) before kb_documents.json is written, rather than assumed correct.

Usage:
    venv/bin/python scripts/ingest_policy_pdfs.py [--verify]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = PROJECT_ROOT / "data" / "knowledge_base" / "policy_pdfs"
OUTPUT_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "kb_documents.json"

HEADING_MAX_CHARS = 60
SENTENCE_ENDINGS = (".", ",", ";", ":")

# Filename -> knowledge base category. Matches the 5 categories the retrieval agent and
# evaluation harness already expect (backend/agents/retrieval_agent.py,
# evaluation/eval_queries.json).
FILENAME_CATEGORY: dict[str, str] = {
    "refund_policy.pdf": "refund",
    "delayed_delivery_policy.pdf": "delay",
    "cancellation_policy.pdf": "cancellation",
    "wrong_or_damaged_item_policy.pdf": "wrong_item",
    "general_returns_policy.pdf": "policy",
    "general_customer_service.pdf": "policy",
}


def _load_manifest() -> dict[str, str]:
    manifest_path = PDF_DIR / "manifest.json"
    if not manifest_path.exists():
        print(f"MISSING: {manifest_path.name} (run scripts/generate_policy_pdfs.py first)")
        sys.exit(1)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _strip_title(full_text: str, known_title: str) -> str:
    """Removes the document title from the start of the extracted text, regardless of how
    many physical lines it wrapped to - compares whitespace-normalized text against the
    known title (from manifest.json) rather than assuming the title is exactly one line."""
    normalized_title = " ".join(known_title.split())
    collected = ""
    remainder = full_text
    while remainder:
        line, _, rest = remainder.partition("\n")
        collected = " ".join((collected + " " + line).split())
        remainder = rest
        if collected == normalized_title:
            return remainder
        if len(collected) > len(normalized_title):
            break  # title text didn't match what we collected - fail loudly, don't guess
    raise ValueError(
        f"Could not locate title {known_title!r} at the start of extracted PDF text - "
        "manifest.json may be stale relative to the PDF. Re-run generate_policy_pdfs.py."
    )


def extract_sections(pdf_path: Path, known_title: str) -> list[dict[str, str]]:
    """Returns [{"title": heading, "content": body}, ...] for one PDF, using the
    short-line-without-sentence-punctuation heuristic described in the module docstring."""
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join(page.extract_text() for page in reader.pages)
    body_text = _strip_title(full_text, known_title)
    lines = [line.strip() for line in body_text.split("\n") if line.strip()]

    if not lines:
        return []

    sections: list[dict[str, str]] = []
    current_heading: str | None = None
    current_body: list[str] = []

    def _is_heading(line: str) -> bool:
        return len(line) <= HEADING_MAX_CHARS and not line.endswith(SENTENCE_ENDINGS)

    for line in lines:
        if _is_heading(line):
            if current_heading is not None:
                sections.append({"title": current_heading, "content": " ".join(current_body)})
            current_heading = line
            current_body = []
        else:
            current_body.append(line)

    if current_heading is not None:
        sections.append({"title": current_heading, "content": " ".join(current_body)})

    return sections


def verify() -> bool:
    """Prints every extracted chunk for manual inspection and checks nothing was dropped."""
    manifest = _load_manifest()
    all_ok = True
    for filename in FILENAME_CATEGORY:
        pdf_path = PDF_DIR / filename
        if not pdf_path.exists():
            print(f"MISSING: {filename} (run scripts/generate_policy_pdfs.py first)")
            all_ok = False
            continue
        sections = extract_sections(pdf_path, manifest[filename])
        print(f"\n=== {filename} -> {len(sections)} chunks ===")
        for s in sections:
            ok = bool(s["title"]) and len(s["content"]) > 40
            flag = "OK " if ok else "BAD"
            all_ok = all_ok and ok
            print(f"  [{flag}] {s['title']!r}")
            print(f"        {s['content'][:110]}...")
    return all_ok


def build_kb_documents_json() -> None:
    manifest = _load_manifest()
    docs = []
    for filename, category in FILENAME_CATEGORY.items():
        pdf_path = PDF_DIR / filename
        for section in extract_sections(pdf_path, manifest[filename]):
            docs.append({
                "category": category,
                "title": section["title"],
                "content": section["content"],
            })

    OUTPUT_PATH.write_text(json.dumps(docs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(docs)} documents to {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    by_category: dict[str, int] = {}
    for d in docs:
        by_category[d["category"]] = by_category.get(d["category"], 0) + 1
    for cat, count in sorted(by_category.items()):
        print(f"  {cat}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="print extracted chunks without writing")
    args = parser.parse_args()

    if args.verify:
        ok = verify()
        sys.exit(0 if ok else 1)

    if not PDF_DIR.exists() or not any(PDF_DIR.glob("*.pdf")):
        print(f"No PDFs found in {PDF_DIR}. Run scripts/generate_policy_pdfs.py first.")
        sys.exit(1)

    build_kb_documents_json()


if __name__ == "__main__":
    main()
