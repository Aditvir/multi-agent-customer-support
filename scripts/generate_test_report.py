"""
Generates docs/TEST_REPORT.md and docs/test_cases.csv by actually running the test suite.

What it does:
  1. Runs pytest (with coverage) under the same environment CI uses: mock LLM, offline
     embeddings and translation, so results are deterministic and spend no API quota.
  2. Reads the results (JUnit XML) and the docstrings of every test (by parsing the source).
  3. Maps each test to the SRS requirements it verifies (REQUIREMENT_RULES below) and builds a
     requirement-traceability matrix.
  4. States plainly which requirements have NO automated test and what other evidence exists.

The mapping is explicit and reviewable on purpose: a test earns a requirement ID only if it
checks something that requirement asks for. A test that matches no rule is listed as unmapped
and the script exits non-zero, so new tests cannot silently escape the traceability matrix.

Prerequisites: Postgres and Redis running with the schema migrated and seeded (the
integration/API tests need them):
    docker compose -f docker/docker-compose.yml up -d postgres redis
    python -m alembic upgrade head && python scripts/seed_db.py

Usage:
    python scripts/generate_test_report.py
"""
from __future__ import annotations

import ast
import csv
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = PROJECT_ROOT / "tests"
DOCS_DIR = PROJECT_ROOT / "docs"

# --------------------------------------------------------------------------------------
# Requirement catalogue: the SRS as approved (report Section 2.2), plus the two safety and
# security statements (2.2.4.2 / 2.2.4.3) and the five approved objectives (Section 1.7).
# --------------------------------------------------------------------------------------
REQUIREMENTS: dict[str, str] = {
    "FR-1": "Accept customer support queries in natural language",
    "FR-2": "Support multilingual query processing",
    "FR-3": "Detect the language of the customer query",
    "FR-4": "Translate customer queries and responses when required",
    "FR-5": "Perform sentiment analysis on customer queries",
    "FR-6": "Identify customer intent for routing and processing",
    "FR-7": "Orchestrator agent routes tasks to specialised agents",
    "FR-8": "Retrieval Agent uses hybrid retrieval (BM25 + vector search)",
    "FR-9": "Action Agent executes external actions (order tracking, refund checking)",
    "FR-10": "Response Agent generates responses using the (fine-tuned) LLM",
    "FR-11": "Compute confidence scores for generated responses",
    "FR-12": "Escalate unresolved or low-confidence queries to human support",
    "FR-13": "Maintain conversation history and logs",
    "FR-14": "Support automatic knowledge base updates and re-indexing",
    "FR-15": "Support comparative evaluation and testing mechanisms",
    "NFR-1": "Scalability for increasing customer requests",
    "NFR-2": "Reliable and stable responses",
    "NFR-3": "High availability during operation",
    "NFR-4": "Modular and maintainable architecture",
    "NFR-5": "Independent modification of agents",
    "NFR-6": "Secure storage of logs and customer history",
    "NFR-7": "Interface easy to use and understand",
    "NFR-8": "Future extension with additional agents or modules",
    "NFR-9": "Tolerate failures without complete shutdown",
    "NFR-10": "Maintain audit logs for all activities",
    "NFR-11": "Deployment across different environments",
    "NFR-12": "Monitoring and observability mechanisms",
    "PR-1": "Average response time below 3 seconds",
    "PR-2": "Retrieval latency within acceptable limits",
    "PR-3": "High response accuracy",
    "PR-4": "High retrieval relevance",
    "PR-5": "Concurrent request processing",
    "PR-6": "Fine-tuned model reduces computational cost vs large baselines",
    "PR-7": "Stable performance under increased load",
    "PR-8": "Monitoring metrics update in near real time",
    "SAFE": "Safety (SRS 2.2.4.2): never deliver a response flagged unsafe; do not fabricate order data",
    "SEC": "Security (SRS 2.2.4.3): no hardcoded secrets, validated input, access control on admin surface",
    "O1": "Objective 1: annotated customer-support dataset",
    "O2": "Objective 2: fine-tune Llama 3 8B with LoRA and deploy as primary LLM",
    "O3": "Objective 3: multi-agent architecture (orchestrator + 3 specialists)",
    "O4": "Objective 4: hybrid RAG with automated re-indexing",
    "O5": "Objective 5: rigorous comparative evaluation",
}

# Requirements verified by means other than pytest. Stated so a gap in the automated suite is
# never mistaken for a gap in the evidence, and so the reverse is never implied either.
OTHER_EVIDENCE: dict[str, str] = {
    "PR-1": "scripts/measure_latency.py on the deployed stack, 30 Nov: English mean 1.90 s, Hindi 3.66 s at the default setting (Hindi fails); 0.98 s and 2.90 s with low reasoning effort.",
    "PR-2": "Per-component latency in the evaluation harness.",
    "PR-5": "scripts/load_test.py: 50 concurrent requests, 10 workers (single machine).",
    "PR-6": "Not measured: needs the fine-tuned model deployed and costed against a baseline.",
    "PR-7": "scripts/load_test.py burst test; no sustained multi-host test exists.",
    "NFR-1": "Not load-tested beyond a single instance; Redis-backed rate limiter lets limits hold across replicas.",
    "NFR-5": "Architectural: each agent is a separate LangGraph node behind a typed state object.",
    "NFR-7": "Manual: demonstration UI (frontend/index.html) and agent console; no usability study.",
    "NFR-8": "Architectural: provider interfaces for LLM, embeddings and translation.",
    "NFR-11": "scripts/smoke_test.py (25 behavioural checks against the running docker compose stack: demo scenarios, access control, Prometheus, Grafana) passed on 29 Nov; run manually, not by pytest.",
    "O3": "Verified through the integration tests listed above; see FR-7.",
}

# Requirements that have tests, but where the tests verify only part of what is asked, usually
# the measurement code or the scaffolding rather than the behaviour itself. Shown as "partially
# covered" so a green row is never read as stronger evidence than it is.
PARTIAL: dict[str, str] = {
    "FR-10": "Prompt/format code and the mock provider are tested; the fine-tuned model is not deployed or tested as the live LLM.",
    "O2": "Dataset/format/masking helpers are tested; no training run or model generation is executed under test.",
    "NFR-1": "Only the cross-replica rate limit is tested; there is no multi-instance load test.",
    "NFR-2": "Input-validation rejection only; no soak or stability test.",
    "NFR-4": "One test (parallel fan-in); modularity is otherwise architectural.",
    "PR-3": "Tests cover the code that MEASURES accuracy and the intent classifier; response accuracy itself is measured by the evaluation harness.",
    "PR-4": "Tests cover the relevance metric code; retrieval relevance itself is measured by the evaluation harness.",
}

# (regex searched against "relative/path.py::Class::test_name", requirement IDs). A test
# receives the UNION of every matching rule.
REQUIREMENT_RULES: list[tuple[str, list[str]]] = [
    (r"api/test_chat_api\.py", ["FR-1"]),
    (r"test_chat_api\.py::.*hindi", ["FR-2", "FR-3", "FR-4", "FR-5"]),
    (r"test_chat_api\.py::.*order_query", ["FR-9", "FR-10"]),
    (r"test_chat_api\.py::.*general_query_is_escalated", ["FR-11", "FR-12"]),
    (r"test_chat_api\.py::.*session", ["FR-13"]),
    (r"test_chat_api\.py::.*(422)", ["NFR-2", "SEC"]),
    (r"test_chat_api\.py::TestHealthEndpoint", ["NFR-3", "NFR-12"]),
    (r"api/test_request_id\.py", ["NFR-10", "NFR-12"]),
    (r"test_admin_api\.py::TestAdminAuth", ["SEC", "NFR-6"]),
    (r"test_admin_api\.py::(?!TestAdminAuth)", ["FR-14", "O4"]),
    (r"integration/test_agent_graph\.py", ["FR-7", "O3"]),
    (r"test_agent_graph\.py::.*(order_specific|nonexistent_order)", ["FR-9", "SAFE"]),
    (r"test_agent_graph\.py::.*retrieval_and_action", ["FR-8", "NFR-4"]),
    (r"test_agent_graph\.py::.*confidence", ["FR-11", "FR-12"]),
    (r"test_agent_graph\.py::.*hindi", ["FR-2", "FR-3", "FR-4", "FR-5"]),
    (r"test_agent_graph\.py::.*customer_intent", ["FR-6"]),
    (r"unit/test_language_detection\.py", ["FR-2", "FR-3"]),
    (r"unit/test_(translation|live_translation|response_localization)\.py", ["FR-2", "FR-4"]),
    (r"test_live_translation\.py::.*fall", ["NFR-9"]),
    (r"test_sentiment_and_guardrails\.py::TestSentiment", ["FR-5"]),
    (r"test_sentiment_and_guardrails\.py::TestGuardrails", ["SAFE", "FR-12"]),
    (r"unit/test_retrieval\.py", ["FR-8", "O4"]),
    (r"unit/test_metrics\.py", ["NFR-12", "PR-8"]),
    (r"unit/test_health_checks\.py", ["NFR-3", "NFR-9", "NFR-12"]),
    (r"unit/test_security\.py", ["SEC", "NFR-6"]),
    (r"test_rate_limit\.py::TestSlidingWindowRateLimiter", ["SEC", "NFR-9"]),   # not PR-7: see OTHER_EVIDENCE
    (r"test_rate_limit\.py::TestRedisSlidingWindowRateLimiter", ["SEC", "NFR-1", "NFR-9"]),
    (r"unit/test_evaluation_metrics\.py", ["FR-15", "PR-3", "PR-4", "O5"]),
    (r"unit/test_finetuning_scaffold\.py", ["FR-10", "O2"]),
    (r"unit/test_dataset_v2\.py", ["O1", "O2"]),
    (r"unit/test_colab_helpers\.py", ["O2", "FR-10"]),
    (r"unit/test_intent_model\.py", ["FR-6", "PR-3"]),
    (r"test_escalation_fix\.py", ["SAFE"]),
    (r"test_input_guardrails\.py::TestOutputLeak", ["SAFE"]),
    (r"test_input_guardrails\.py::(?!TestOutputLeak)", ["SAFE", "SEC"]),
    (r"test_order_verification", ["SEC", "SAFE", "FR-9"]),
    (r"test_llm_fallback\.py", ["NFR-9", "NFR-3", "NFR-12", "FR-12", "FR-10"]),
    (r"unit/test_retrieval_eval\.py", ["FR-15", "O5", "FR-8", "PR-4"]),
    (r"unit/test_escalation_api\.py", ["FR-12", "FR-13", "NFR-10"]),
    (r"test_escalation_api\.py::TestAuth", ["SEC", "NFR-6"]),
]

LEVELS = {"unit": "Unit", "integration": "Integration", "api": "API / system"}
CI_ENV = {"LLM_PROVIDER": "mock", "EMBEDDING_PROVIDER": "lsa", "TRANSLATION_PROVIDER": "dictionary"}


# --------------------------------------------------------------------------------------
# Running and parsing
# --------------------------------------------------------------------------------------
def run_pytest(workdir: Path) -> tuple[Path, Path, int, str]:
    junit, cov = workdir / "junit.xml", workdir / "coverage.json"
    command = [
        sys.executable, "-X", "utf8", "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider",
        f"--junitxml={junit}", "--cov=backend", f"--cov-report=json:{cov}", "--cov-report=",
    ]
    result = subprocess.run(
        command, cwd=PROJECT_ROOT, env={**os.environ, **CI_ENV}, capture_output=True, text=True, encoding="utf-8"
    )
    return junit, cov, result.returncode, result.stdout[-1500:]


def docstrings() -> dict[str, str]:
    """'relative/path.py::Class::test_name' (and '...::test_name' for module-level tests) ->
    first line of the test's docstring."""
    found: dict[str, str] = {}
    for path in sorted(TESTS_DIR.rglob("test_*.py")):
        rel = path.relative_to(PROJECT_ROOT).as_posix().removeprefix("tests/")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                doc = ast.get_docstring(node)
                if doc:
                    found[f"{rel}::{node.name}"] = doc.strip().splitlines()[0]
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                        doc = ast.get_docstring(item)
                        if doc:
                            found[f"{rel}::{node.name}::{item.name}"] = doc.strip().splitlines()[0]
    return found


def humanise(test_name: str) -> str:
    text = test_name.removeprefix("test_").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def parse_junit(junit: Path) -> list[dict]:
    """One row per test FUNCTION; parametrised cases are folded into their function."""
    docs = docstrings()
    grouped: dict[str, dict] = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        classname = case.get("classname", "")
        parts = classname.split(".")           # tests.unit.test_x.TestClass  or  tests.unit.test_x
        module_idx = next(i for i, p in enumerate(parts) if p.startswith("test_"))
        rel = "/".join(parts[1:module_idx + 1]) + ".py"
        cls = parts[module_idx + 1] if len(parts) > module_idx + 1 else ""
        name = case.get("name", "").split("[")[0]
        node_id = f"{rel}::{cls}::{name}" if cls else f"{rel}::{name}"
        key = node_id
        row = grouped.setdefault(key, {
            "node_id": node_id, "file": rel, "cls": cls, "name": name,
            "level": LEVELS.get(rel.split("/")[0], rel.split("/")[0]),
            "cases": 0, "failed": 0, "skipped": 0, "seconds": 0.0, "skip_reason": "",
            "description": docs.get(node_id) or humanise(name),
        })
        row["cases"] += 1
        row["seconds"] += float(case.get("time", 0))
        if case.find("failure") is not None or case.find("error") is not None:
            row["failed"] += 1
        skipped = case.find("skipped")
        if skipped is not None:
            row["skipped"] += 1
            row["skip_reason"] = (skipped.get("message") or "")[:90]
    rows = sorted(grouped.values(), key=lambda r: (r["file"], r["cls"], r["name"]))
    for i, row in enumerate(rows, 1):
        row["tc"] = f"TC-{i:03d}"
        row["status"] = "FAIL" if row["failed"] else "SKIP" if row["skipped"] == row["cases"] else "PASS"
        row["requirements"] = requirements_for(row["node_id"])
    return rows


def requirements_for(node_id: str) -> list[str]:
    ids: set[str] = set()
    for pattern, reqs in REQUIREMENT_RULES:
        if re.search(pattern, node_id):
            ids.update(reqs)
    return sorted(ids, key=lambda r: (re.sub(r"[-\d]", "", r) != "FR", list(REQUIREMENTS).index(r)))


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "n/a"


def render(rows: list[dict], cov: dict, exit_code: int, tail: str) -> str:
    total_cases = sum(r["cases"] for r in rows)
    passed = sum(r["cases"] - r["failed"] - r["skipped"] for r in rows)
    failed = sum(r["failed"] for r in rows)
    skipped = sum(r["skipped"] for r in rows)
    seconds = sum(r["seconds"] for r in rows)
    coverage = cov["totals"]["percent_covered"]
    by_level: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r)

    out: list[str] = []
    w = out.append
    w("# Test Report\n")
    w(f"Generated {datetime.now().strftime('%d %B %Y, %H:%M')} by `scripts/generate_test_report.py` "
      "(re-run it to refresh; nothing here is hand-edited).\n")
    verdict = "**ALL PASSING**" if exit_code == 0 and failed == 0 else f"**{failed} FAILING**"
    w("## 1. Summary\n")
    w(f"| Result | Test functions | Executed cases (incl. parametrised) |\n|---|---|---|")
    w(f"| {verdict} | {len(rows)} | {total_cases} |")
    w(f"\n- Executed cases: passed **{passed}** | failed **{failed}** | skipped **{skipped}** "
      f"(a parametrised test counts once per case) | run time {seconds:.1f}s (sum of test times)")
    w(f"- Statement coverage of `backend/`: **{coverage:.1f}%** "
      f"({cov['totals']['covered_lines']} of {cov['totals']['num_statements']} statements)")
    w("- Skipped tests are real-tokeniser checks that need `transformers`, which is deliberately not in the "
      "main requirements; they are run separately (see Section 6).\n")

    w("## 2. Test environment\n")
    w("| Item | Value |\n|---|---|")
    for k, v in [
        ("Platform", f"{platform.system()} {platform.release()}"),
        ("Python", platform.python_version()),
        ("pytest / pytest-cov", f"{version('pytest')} / {version('pytest-cov')}"),
        ("FastAPI / SQLAlchemy / LangGraph", f"{version('fastapi')} / {version('sqlalchemy')} / {version('langgraph')}"),
        ("Database / cache", "PostgreSQL 16, Redis 7 (docker compose), schema migrated and seeded"),
        ("LLM provider", "`mock`: deterministic, so results do not depend on a live model or spend API quota"),
        ("Embeddings / translation", "`lsa` offline embeddings / `dictionary` offline translation (same as CI)"),
    ]:
        w(f"| {k} | {cell(v)} |")
    w("")

    w("## 3. Results by level and module\n")
    w("| Level | Module | Test functions | Passed | Failed | Skipped |\n|---|---|---|---|---|---|")
    for level in LEVELS.values():
        modules: dict[str, list[dict]] = defaultdict(list)
        for r in by_level.get(level, []):
            modules[r["file"]].append(r)
        for module, items in sorted(modules.items()):
            p = sum(1 for i in items if i["status"] == "PASS")
            f = sum(1 for i in items if i["status"] == "FAIL")
            s = sum(1 for i in items if i["status"] == "SKIP")
            w(f"| {level} | `{module}` | {len(items)} | {p} | {f} | {s} |")
    w("")

    w("## 4. Requirement traceability matrix\n")
    w("Each test is mapped to the requirements it genuinely verifies (rules in `scripts/generate_test_report.py`). "
      "A requirement with no automated test is shown as such, with the other evidence that exists.\n")
    w("| ID | Requirement | Tests | Passing | Status / other evidence |\n|---|---|---|---|---|")
    uncovered = []
    for rid, text in REQUIREMENTS.items():
        tests = [r for r in rows if rid in r["requirements"]]
        ok = sum(1 for t in tests if t["status"] == "PASS")
        bad = sum(1 for t in tests if t["status"] == "FAIL")
        skipped_n = sum(1 for t in tests if t["status"] == "SKIP")
        if tests:
            if bad:
                status = f"**FAILING ({bad})**"
            elif rid in PARTIAL:
                status = f"**Partially covered.** {PARTIAL[rid]}"
            elif skipped_n:
                status = f"Covered ({skipped_n} skipped in this run, see Section 6)"
            else:
                status = "Covered"
            extra = f" {OTHER_EVIDENCE[rid]}" if rid in OTHER_EVIDENCE else ""
            w(f"| {rid} | {cell(text)} | {len(tests)} | {ok} | {cell(status).rstrip(".")}.{cell(extra)} |")
        else:
            uncovered.append(rid)
            w(f"| {rid} | {cell(text)} | 0 | 0 | **No automated test.** {cell(OTHER_EVIDENCE.get(rid, 'No other evidence recorded.'))} |")
    w("")
    if uncovered:
        w(f"**Requirements with no automated test:** {', '.join(uncovered)}. "
          "These rest on the other evidence shown, which is weaker than a repeatable automated check; "
          "the report should say so rather than imply full coverage.\n")

    w("## 5. Test cases\n")
    w("| TC | Level | Module | Test | What it verifies | Requirements | Result |\n|---|---|---|---|---|---|---|")
    for r in rows:
        where = f"{r['cls']}." if r["cls"] else ""
        n = f" ({r['cases']} cases)" if r["cases"] > 1 else ""
        result = r["status"] + (f" ({r['skip_reason']})" if r["status"] == "SKIP" and r["skip_reason"] else "")
        w(f"| {r['tc']} | {r['level']} | `{Path(r['file']).name}` | `{where}{r['name']}`{n} | "
          f"{cell(r['description'])} | {', '.join(r['requirements']) or '-'} | {result} |")
    w("")

    failures = [r for r in rows if r["status"] == "FAIL"]
    if failures:
        w("## Failures\n")
        for r in failures:
            w(f"- `{r['node_id']}`: {r['failed']} case(s) failed")
        w("")

    w("## 6. Not covered by this run (honest gaps)\n")
    w("- **GPU code is untested:** the Colab notebooks' model loading, training and generation cells have never "
      "been executed under test. Their tokenising, masking and scoring helpers are tested on a CPU.")
    w("- **Real-tokeniser tests** (`test_colab_helpers.py::TestRealLlama3Tokenizer`) are skipped here and run in a "
      "separate environment with `transformers` installed.")
    w("- **Redis rate-limiter Lua** is tested against `fakeredis` executing the real script, not a live Redis server.")
    w("- **Escalation API** tests run on in-memory SQLite, not Postgres.")
    w("- **Browser behaviour:** `frontend/index.html` and `frontend/agent_console.html` have no automated UI tests.")
    w("- **Performance requirements** (PR-1, PR-2, PR-5, PR-7) are measured by the load-test script and the "
      "evaluation harness, not by pytest, and must be re-measured with a live LLM for the final report.")
    w("- **LLM answer quality** is not tested here; it is measured by the evaluation harness and the dataset v2 evaluation.\n")
    w("## 7. How to reproduce\n")
    w("```\ndocker compose -f docker/docker-compose.yml up -d postgres redis\n"
      "python -m alembic upgrade head && python scripts/seed_db.py\n"
      "python scripts/generate_test_report.py\n```")
    return "\n".join(out) + "\n"


def write_csv(rows: list[dict]) -> None:
    with (DOCS_DIR / "test_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["TC", "Level", "Module", "Class", "Test", "Cases", "Description", "Requirements", "Result"])
        for r in rows:
            writer.writerow([r["tc"], r["level"], r["file"], r["cls"], r["name"], r["cases"],
                             r["description"], " ".join(r["requirements"]), r["status"]])


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        junit, cov_path, exit_code, tail = run_pytest(Path(tmp))
        if not junit.exists():
            print("pytest did not produce results:\n" + tail)
            return 2
        rows = parse_junit(junit)
        cov = json.loads(cov_path.read_text(encoding="utf-8"))
    unmapped = [r["node_id"] for r in rows if not r["requirements"]]
    (DOCS_DIR / "TEST_REPORT.md").write_text(render(rows, cov, exit_code, tail), encoding="utf-8")
    write_csv(rows)
    passed = sum(r["status"] == "PASS" for r in rows)
    print(f"{len(rows)} test functions: {passed} pass, {sum(r['status'] == 'FAIL' for r in rows)} fail, "
          f"{sum(r['status'] == 'SKIP' for r in rows)} skip | coverage {cov['totals']['percent_covered']:.1f}%")
    print(f"wrote {DOCS_DIR / 'TEST_REPORT.md'} and test_cases.csv")
    if unmapped:
        print("\nUNMAPPED TESTS (add a rule to REQUIREMENT_RULES):")
        for node in unmapped:
            print("  ", node)
        return 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
