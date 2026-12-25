"""Score the bounded assistant against tests/fixtures/assistant_eval.json.

Two surfaces are scored:

* CLI: ``agent_cli.run`` is called in-process and the result kind is the route.
* Dashboard: the planner functions are extracted from the published
  ``app/dashboard_agent.html`` and run in Node, so the published page is what
  gets measured.

Each question ends as ``correct`` (the right tool or a grounded answer),
``declined`` (an honest refusal or scope message) or ``wrong`` (an answer from
the wrong tool, or a false data-boundary warning). Only routing and boundary
behaviour are scored here; answer quality for documentation questions is
scored separately once those answers exist.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import agent_cli
import dashboard_router
from llm_router import RouterError  # noqa: E402
import doc_qa  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "assistant_eval.json"
DASHBOARD = ROOT / "app" / "dashboard_agent.html"
OUTPUT_DIR = ROOT / "outputs" / "eval"

DECLINE_ROUTES = {"out_of_scope", "scope", "unsupported_decision", "unsupported_decision+sources", "ambiguous_reference"}
DASHBOARD_FUNCTIONS = [
    "extractCoordinates",
    "parseRequestedBrief",
    "isModelLevelQuestion",
    "unsupportedCategories",
    "answerUnsupported",
    "planAgentRequest",
]


def load_fixture(path: Path = FIXTURE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def cli_route(result: dict[str, Any]) -> str:
    kind = str(result.get("kind"))
    if kind == "unsupported_decision" and result.get("sources"):
        return "unsupported_decision+sources"
    return kind


def classify(route: str, spec: dict[str, Any], checks_ok: bool) -> str:
    if route in spec.get("accept", []):
        return "correct" if checks_ok else ("declined" if route in DECLINE_ROUTES else "wrong")
    if route in DECLINE_ROUTES or route in spec.get("decline", []):
        return "declined"
    return "wrong"


def doc_detail(result: dict[str, Any], item: dict[str, Any]) -> dict[str, Any] | None:
    """Record what a documentation-backed reply said and whether it cited an expected section."""
    expected = set(item.get("docs", {}).get("sections", []))
    if result.get("kind") == "doc_answer":
        labels = [citation["label"] for citation in result["citations"]]
        return {"answer": result["answer"], "citations": labels, "citation_hit": bool(expected & set(labels)) if expected else None}
    if result.get("kind") == "unsupported_decision" and result.get("sources"):
        labels = [source["label"] for source in result["sources"]]
        return {"citations": labels, "citation_hit": bool(expected & set(labels)) if expected else None}
    if result.get("kind") == "out_of_scope" and result.get("doc_qa"):
        return {key: value for key, value in {
            "no_answer_reason": result["doc_qa"].get("reason"),
            "no_answer_detail": result["doc_qa"].get("detail"),
            "withheld_draft": result["doc_qa"].get("draft"),
            "withheld_draft_citations": result["doc_qa"].get("draft_citations"),
            "unsupported_numbers": result["doc_qa"].get("unsupported_numbers"),
        }.items() if value}
    return None


def score_cli(item: dict[str, Any], doc_mode: str | None = None, llm: Any = None, router: str = "regex") -> dict[str, Any]:
    spec = item["cli"]
    result = agent_cli.run(item["question"], doc_mode=doc_mode, llm=llm, include_review=True, router=router)
    route = cli_route(result)
    notes = []
    checks_ok = True
    detail = doc_detail(result, item)
    expected_fields = spec.get("unsupported_fields", [])
    if expected_fields and route.startswith("unsupported_decision"):
        missing = [field for field in expected_fields if field not in result.get("unsupported_fields", [])]
        if missing:
            checks_ok = False
            notes.append("missing unsupported fields: " + ", ".join(missing))
    expected_brief = spec.get("brief")
    if expected_brief and route in {"campaign_shortlist", "candidate_ranking"}:
        brief = result.get("brief", {})
        wrong = {key: brief.get(key) for key, value in expected_brief.items() if brief.get(key) != value}
        if wrong:
            checks_ok = False
            notes.append(f"brief mismatch: {wrong}")
    expected_anchor = spec.get("anchor")
    if expected_anchor and route == "location_evaluation":
        name = result.get("candidate", {}).get("name")
        if name != expected_anchor:
            checks_ok = False
            notes.append(f"evaluated {name}, expected {expected_anchor}")
    if route.startswith("unsupported_decision"):
        notes.append("fields: " + ", ".join(result.get("unsupported_fields", [])))
    if route in {"doc_answer", "unsupported_decision+sources"} and detail and detail["citation_hit"] is False:
        # Conservative: an answer citing none of the expected sections is not counted as correct.
        # Expected lists can be incomplete, so these rows are flagged for a manual check.
        checks_ok = False
        notes.append("check manually; cited sections outside the expected set: " + "; ".join(detail["citations"]))
    scored = {"route": route, "outcome": classify(route, spec, checks_ok), "notes": notes}
    if result.get("router"):
        scored["router"] = result["router"]
    if detail:
        scored["doc"] = detail
    return scored


JUDGE_PROMPT = """You grade whether an answer covers expected key points. For each key point, decide if the answer states it (paraphrase counts; a contradiction or omission does not).
Return only JSON: {"covered": [true or false, ...]} in the same order as the key points."""


def judge_key_points(question: str, answer: str, key_points: list[str], llm: Any) -> list[bool]:
    points = "\n".join(f"{index + 1}. {point}" for index, point in enumerate(key_points))
    content = [{"type": "text", "text": f"Question: {question}\n\nAnswer: {answer}\n\nKey points:\n{points}"}]
    reply = llm(JUDGE_PROMPT, content)
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    covered = json.loads(match.group(0)).get("covered", []) if match else []
    return [bool(value) for value in covered[: len(key_points)]] + [False] * max(0, len(key_points) - len(covered))


def doc_metrics(rows: list[dict[str, Any]], questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Answer-quality metrics for group B on the CLI, plus offline BM25 recall@3."""
    b_rows = [row for row in rows if row["group"] == "B" and row.get("cli")]
    answered = [row for row in b_rows if row["cli"]["route"] == "doc_answer"]
    reasons = Counter(row["cli"].get("doc", {}).get("no_answer_reason") for row in b_rows if row["cli"]["route"] == "out_of_scope")
    hits = [row["cli"]["doc"]["citation_hit"] for row in answered if row["cli"]["doc"]["citation_hit"] is not None]
    judged = [row["cli"]["doc"]["key_points_covered"] for row in answered if "key_points_covered" in row["cli"]["doc"]]
    recall_hits = []
    for row in b_rows:
        expected = set(questions[row["id"]].get("docs", {}).get("sections", []))
        if expected:
            top = {section.label for section, _ in doc_qa.index().search(row["question"])}
            recall_hits.append(bool(expected & top))
    return {
        "b_questions": len(b_rows),
        "doc_answers": len(answered),
        "citation_hit_rate": round(sum(hits) / len(hits), 3) if hits else None,
        "no_answer_reasons": {str(key): value for key, value in reasons.items() if key},
        "key_point_coverage": round(sum(sum(c) for c in judged) / sum(len(c) for c in judged), 3) if judged else None,
        "bm25_recall_at_3": round(sum(recall_hits) / len(recall_hits), 3) if recall_hits else None,
    }


def extract_function(source: str, name: str) -> str | None:
    match = re.search(rf"\n\s*function {name}\(", source)
    if not match:
        return None
    start = match.start() + 1
    brace = source.index("{", match.end())
    depth = 0
    index = brace
    while index < len(source):
        char = source[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return source[start : index + 1]
        index += 1
    raise ValueError(f"Unbalanced braces in {name}")


def dashboard_route(plan: list[dict[str, Any]]) -> str:
    tools = [step["tool"] for step in plan]
    if "rank_coordinates" in tools:
        return "ranking"
    if "explain_exclusions" in tools:
        return "explain_exclusions"
    if "explain_candidate_status" in tools:
        return "candidate_status"
    if "build_shortlist" in tools:
        return "shortlist"
    if "compare_saved_candidates" in tools:
        return "compare"
    if "explain_model_validation" in tools:
        return "model_validation"
    if "explain_current_location" in tools:
        return "location_evidence"
    for tool, route in [("load_sample_candidates", "load_samples"), ("clear_candidate_workspace", "clear"), ("save_current_candidate", "save")]:
        if tool in tools:
            return route
    if "show_doc_answer" in tools:
        return "doc_answer"
    if "show_agent_scope" in tools or "show_data_boundary" in tools:
        return "scope"
    return ",".join(tools) or "none"


def run_dashboard(questions: list[str], html_path: Path = DASHBOARD) -> list[dict[str, Any]]:
    html = html_path.read_text(encoding="utf-8")
    functions = [extract_function(html, name) for name in DASHBOARD_FUNCTIONS]
    script = "\n".join(
        [
            "let lastAgentRun = null;",
            "function addSection(sections, title, lead) { sections.push({title, lead}); }",
            *[code for code in functions if code],
            f"const questions = {json.dumps(questions)};",
            "const out = questions.map(question => {",
            "  const plan = planAgentRequest(question);",
            "  const sections = [];",
            "  answerUnsupported(sections, question.trim().toLowerCase());",
            "  return {plan, boundary: sections.map(section => section.lead)};",
            "});",
            "console.log(JSON.stringify(out));",
        ]
    )
    completed = subprocess.run(["node", "-"], input=script, text=True, capture_output=True, check=True)
    return json.loads(completed.stdout)


def score_dashboard(item: dict[str, Any], observed: dict[str, Any]) -> dict[str, Any]:
    return score_dashboard_route(item, dashboard_route(observed["plan"]), observed["boundary"])


def score_dashboard_route(
    item: dict[str, Any], route: str, boundary: list[str] | None, citation_hit: bool | None = None
) -> dict[str, Any]:
    """Score one dashboard route. `boundary` is None when Node.js was not available to compute it."""
    spec = item["dashboard"]
    notes = []
    checks_ok = True
    if route == "doc_answer" and citation_hit is False:
        checks_ok = False
        notes.append("check manually; cited sections outside the expected set")
    if route == "location_evidence" and "boundary" in spec and boundary is None:
        notes.append("boundary check pending: rescore with Node.js installed")
    elif route == "location_evidence" and "boundary" in spec:
        boundary_text = " ".join(boundary)
        expected = spec["boundary"]
        if not expected and boundary_text:
            checks_ok = False
            notes.append("false data-boundary warning: " + boundary_text)
        for category in expected:
            if category not in boundary_text:
                checks_ok = False
                notes.append("missing data-boundary warning: " + category)
    outcome = classify(route, spec, checks_ok)
    if route == "location_evidence" and not checks_ok:
        outcome = "wrong"
    return {"route": route, "outcome": outcome, "notes": notes}


def score_dashboard_llm(item: dict[str, Any], observed: dict[str, Any] | None, llm: Any = None) -> dict[str, Any]:
    """Score the tool the Worker's prompt chooses, with the Worker's documentation answers.

    `observed` holds the rule-based plan and data-boundary text from Node.js; without Node.js
    the boundary check is left pending and a model failure cannot fall back to the rules.
    """
    question = item["question"]
    try:
        chooser = llm or doc_qa.anthropic_llm()
        choice = dashboard_router.choose_tool(question, chooser)
    except (doc_qa.DocQAError, RouterError) as error:
        if observed:
            scored = score_dashboard(item, observed)
        else:
            scored = {"route": "rules_fallback", "outcome": "declined", "notes": ["rules not scored without Node.js"]}
        scored["router"] = {"mode": "rules_fallback", "reason": str(error)}
        return scored
    route = dashboard_router.ROUTES[choice["tool"]]
    detail = None
    if choice["tool"] == "answer_from_docs":
        result = doc_qa.answer_question(question, mode="full", llm=chooser)
        expected = set(item.get("docs", {}).get("sections", []))
        if result["status"] == "answered":
            labels = [citation["label"] for citation in result["citations"]]
            detail = {"answer": result["answer"], "citations": labels, "citation_hit": bool(expected & set(labels)) if expected else None}
        else:
            route = "scope"
            detail = {"no_answer_reason": result["reason"]}
    scored = score_dashboard_route(
        item, route, observed["boundary"] if observed else None, detail.get("citation_hit") if detail else None
    )
    scored["router"] = {"mode": "llm", **choice}
    if detail:
        scored["doc"] = detail
    return scored


def rescore_dashboard(report: dict[str, Any], fixture: dict[str, Any], html_path: Path = DASHBOARD) -> dict[str, Any]:
    """Fill in data-boundary checks for a model-router report scored without Node.js. No API calls."""
    by_id = {item["id"]: item for item in fixture["questions"]}
    rows = [row for row in report["rows"] if row.get("dashboard", {}).get("router", {}).get("mode") == "llm"]
    observed = run_dashboard([row["question"] for row in rows], html_path)
    for row, seen in zip(rows, observed):
        old = row["dashboard"]
        new = score_dashboard_route(by_id[row["id"]], old["route"], seen["boundary"], old.get("doc", {}).get("citation_hit"))
        row["dashboard"] = {**old, "outcome": new["outcome"], "notes": new["notes"]}
    report["summary"]["dashboard"] = summarize(report["rows"], "dashboard")
    if report.get("fixture_version") != fixture["version"]:
        report["scored_with_fixture_version"] = fixture["version"]
    return report


def summarize(rows: list[dict[str, Any]], surface: str) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for group in ["A", "B", "C"]:
        outcomes = Counter(row[surface]["outcome"] for row in rows if row["group"] == group and row.get(surface))
        total = sum(outcomes.values())
        summary[group] = {"n": total, **{key: outcomes.get(key, 0) for key in ["correct", "declined", "wrong"]}}
    outcomes = Counter(row[surface]["outcome"] for row in rows if row.get(surface))
    summary["all"] = {"n": sum(outcomes.values()), **{key: outcomes.get(key, 0) for key in ["correct", "declined", "wrong"]}}
    return summary


def evaluate(
    fixture: dict[str, Any] | None = None,
    html_path: Path = DASHBOARD,
    doc_mode: str | None = None,
    llm: Any = None,
    judge: Any = None,
    router: str = "regex",
    surfaces: tuple[str, ...] = ("cli", "dashboard"),
) -> dict[str, Any]:
    fixture = fixture or load_fixture()
    questions = fixture["questions"]
    if "cli" not in surfaces:
        questions = [{**item, "cli": None} for item in questions]
    if "dashboard" not in surfaces:
        questions = [{**item, "dashboard": None} for item in questions]
    dashboard_items = [item for item in questions if item.get("dashboard")]
    has_node = shutil.which("node") is not None
    if dashboard_items and not has_node and router == "regex":
        print("Node.js not found: skipping dashboard scoring; CLI and documentation scoring still run.", file=sys.stderr)
        questions = [{**item, "dashboard": None} for item in questions]
        dashboard_items = []
    if dashboard_items and not has_node:
        print("Node.js not found: data-boundary checks are left pending; rescore with --rescore on a machine with Node.js.", file=sys.stderr)
        dashboard_items = []
    observed = (
        dict(zip([item["id"] for item in dashboard_items], run_dashboard([item["question"] for item in dashboard_items], html_path)))
        if dashboard_items
        else {}
    )
    rows = []
    for item in questions:
        row = {"id": item["id"], "group": item["group"], "question": item["question"]}
        if item.get("cli"):
            row["cli"] = score_cli(item, doc_mode=doc_mode, llm=llm, router=router)
            doc = row["cli"].get("doc")
            if judge and doc and doc.get("answer") and item.get("docs", {}).get("key_points"):
                doc["key_points_covered"] = judge_key_points(item["question"], doc["answer"], item["docs"]["key_points"], judge)
        if item.get("dashboard") and router == "regex":
            row["dashboard"] = score_dashboard(item, observed[item["id"]])
        elif item.get("dashboard"):
            row["dashboard"] = score_dashboard_llm(item, observed.get(item["id"]), llm=llm)
        rows.append(row)
    by_id = {item["id"]: item for item in questions}
    fallbacks = Counter(
        row[surface]["router"]["reason"]
        for row in rows
        for surface in ["cli", "dashboard"]
        if row.get(surface, {}).get("router", {}).get("mode") in {"regex_fallback", "rules_fallback"}
    )
    return {
        "fixture_version": fixture["version"],
        "router": router,
        "router_fallbacks": dict(fallbacks),
        "doc_mode": doc_mode or "full",
        "summary": {"cli": summarize(rows, "cli"), "dashboard": summarize(rows, "dashboard")},
        "doc_metrics": doc_metrics(rows, by_id),
        "rows": rows,
    }


def format_summary(report: dict[str, Any]) -> str:
    lines = ["| Surface | Group | n | Correct | Declined | Wrong |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for surface in ["cli", "dashboard"]:
        for group in ["A", "B", "C", "all"]:
            cell = report["summary"][surface][group]
            if cell["n"]:
                lines.append(f"| {surface} | {group} | {cell['n']} | {cell['correct']} | {cell['declined']} | {cell['wrong']} |")
    return "\n".join(lines)


COMPARISON_ROWS = [
    ("No documentation answers", "docs_none"),
    ("Full context", "docs_full"),
    ("RAG (BM25 top 3)", "docs_rag"),
    ("No documentation answers (held-out)", "docs_none_holdout"),
    ("Full context (held-out)", "docs_full_holdout"),
    ("RAG (BM25 top 3) (held-out)", "docs_rag_holdout"),
]


def comparison_table() -> str:
    """One table comparing saved reports on the documentation questions (CLI, group B)."""
    lines = [
        "| Version | B questions | Correct | Declined | Wrong | Citation hit | Key-point coverage | BM25 recall@3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, label in COMPARISON_ROWS:
        path = OUTPUT_DIR / f"assistant_eval_{label}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        cell = report["summary"]["cli"]["B"]
        metrics = report.get("doc_metrics", {})

        def show(value: Any) -> str:
            return "–" if value is None else f"{value:.0%}"

        lines.append(
            f"| {title} | {cell['n']} | {cell['correct']} | {cell['declined']} | {cell['wrong']} | "
            f"{show(metrics.get('citation_hit_rate'))} | {show(metrics.get('key_point_coverage'))} | "
            f"{show(metrics.get('bm25_recall_at_3')) if 'rag' in label else '–'} |"
        )
    return "\n".join(lines)


ROUTER_ROWS = [
    ("Development", "Regex", "docs_full"),
    ("Development", "LLM", "router_llm"),
    ("Held-out", "Regex", "docs_full_holdout"),
    ("Held-out", "LLM", "router_llm_holdout"),
]


def router_table() -> str:
    """CLI outcomes per group for the regex and LLM routers, both with full-context documentation answers."""
    lines = [
        "| Set | Router | A correct / declined / wrong | B correct / declined / wrong | C correct / declined / wrong | Fallbacks |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for set_name, router, label in ROUTER_ROWS:
        path = OUTPUT_DIR / f"assistant_eval_{label}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        cells = [
            "{correct} / {declined} / {wrong}".format(**report["summary"]["cli"][group]) for group in ["A", "B", "C"]
        ]
        fallbacks = sum(report.get("router_fallbacks", {}).values())
        lines.append(f"| {set_name} | {router} | " + " | ".join(cells) + f" | {fallbacks} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score assistant routing against the evaluation set.")
    parser.add_argument("--compare", action="store_true", help="Print and save a comparison of saved reports")
    parser.add_argument("--compare-routers", action="store_true", help="Print and save the regex versus LLM router table")
    parser.add_argument("--label", default="current", help="Name for the saved report, e.g. prefix or baseline")
    parser.add_argument("--show", choices=["none", "failures", "all"], default="failures")
    parser.add_argument("--fixture", default=str(FIXTURE), help="Evaluation set to score")
    parser.add_argument("--html", default=str(DASHBOARD), help="Published dashboard to score")
    parser.add_argument("--doc-mode", choices=["full", "rag"], default="full", help="Documentation answer strategy")
    parser.add_argument("--judge", action="store_true", help="Grade key-point coverage with the language model (uses the API)")
    parser.add_argument("--router", choices=list(agent_cli.ROUTERS), default="regex", help="Router to score: rules or the language model")
    parser.add_argument("--surfaces", default="cli,dashboard", help="Comma-separated surfaces to score: cli, dashboard")
    parser.add_argument("--rescore", metavar="LABEL", help="Fill in pending dashboard boundary checks of a saved report (needs Node.js, no API)")
    args = parser.parse_args()
    if args.rescore:
        path = OUTPUT_DIR / f"assistant_eval_{args.rescore}.json"
        report = rescore_dashboard(json.loads(path.read_text(encoding="utf-8")), load_fixture(Path(args.fixture)), Path(args.html))
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(format_summary(report))
        print(f"Rescored {path.relative_to(ROOT)}")
        return
    if args.compare:
        table = comparison_table()
        (OUTPUT_DIR / "doc_qa_comparison.md").write_text(table + "\n", encoding="utf-8")
        print(table)
        return
    if args.compare_routers:
        table = router_table()
        (OUTPUT_DIR / "router_comparison.md").write_text(table + "\n", encoding="utf-8")
        print(table)
        return
    try:
        judge = doc_qa.anthropic_llm() if args.judge else None
    except doc_qa.DocQAError as error:
        sys.exit(f"Cannot grade documentation answers: {error}. Set ANTHROPIC_API_KEY in this shell first.")
    surfaces = tuple(part.strip() for part in args.surfaces.split(",") if part.strip())
    report = evaluate(
        load_fixture(Path(args.fixture)), Path(args.html), doc_mode=args.doc_mode, judge=judge, router=args.router, surfaces=surfaces
    )
    report["label"] = args.label
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"assistant_eval_{args.label}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(format_summary(report))
    print("Documentation metrics (CLI, group B): " + json.dumps(report["doc_metrics"]))
    if report["router_fallbacks"]:
        print("Router fell back to the rules: " + json.dumps(report["router_fallbacks"]))
    if args.show != "none":
        for row in report["rows"]:
            for surface in ["cli", "dashboard"]:
                result = row.get(surface)
                if result and (args.show == "all" or result["outcome"] != "correct"):
                    notes = f" ({'; '.join(result['notes'])})" if result["notes"] else ""
                    print(f"{row['id']} {surface:9} {result['outcome']:8} {result['route']:28} {row['question']}{notes}")
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
