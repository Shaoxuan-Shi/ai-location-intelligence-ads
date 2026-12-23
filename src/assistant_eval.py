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
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import agent_cli  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "assistant_eval.json"
DASHBOARD = ROOT / "app" / "dashboard_agent.html"
OUTPUT_DIR = ROOT / "outputs" / "eval"

DECLINE_ROUTES = {"out_of_scope", "scope", "unsupported_decision", "unsupported_decision+sources"}
DASHBOARD_FUNCTIONS = [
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


def score_cli(item: dict[str, Any]) -> dict[str, Any]:
    spec = item["cli"]
    result = agent_cli.run(item["question"])
    route = cli_route(result)
    notes = []
    checks_ok = True
    expected_fields = spec.get("unsupported_fields", [])
    if expected_fields and route.startswith("unsupported_decision"):
        missing = [field for field in expected_fields if field not in result.get("unsupported_fields", [])]
        if missing:
            checks_ok = False
            notes.append("missing unsupported fields: " + ", ".join(missing))
    expected_brief = spec.get("brief")
    if expected_brief and route == "campaign_shortlist":
        brief = result.get("brief", {})
        wrong = {key: brief.get(key) for key, value in expected_brief.items() if brief.get(key) != value}
        if wrong:
            checks_ok = False
            notes.append(f"brief mismatch: {wrong}")
    if route.startswith("unsupported_decision"):
        notes.append("fields: " + ", ".join(result.get("unsupported_fields", [])))
    return {"route": route, "outcome": classify(route, spec, checks_ok), "notes": notes}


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
    if "show_agent_scope" in tools:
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
    spec = item["dashboard"]
    route = dashboard_route(observed["plan"])
    boundary_text = " ".join(observed["boundary"])
    notes = []
    checks_ok = True
    if route == "location_evidence" and "boundary" in spec:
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


def summarize(rows: list[dict[str, Any]], surface: str) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for group in ["A", "B", "C"]:
        outcomes = Counter(row[surface]["outcome"] for row in rows if row["group"] == group and row.get(surface))
        total = sum(outcomes.values())
        summary[group] = {"n": total, **{key: outcomes.get(key, 0) for key in ["correct", "declined", "wrong"]}}
    outcomes = Counter(row[surface]["outcome"] for row in rows if row.get(surface))
    summary["all"] = {"n": sum(outcomes.values()), **{key: outcomes.get(key, 0) for key in ["correct", "declined", "wrong"]}}
    return summary


def evaluate(fixture: dict[str, Any] | None = None, html_path: Path = DASHBOARD) -> dict[str, Any]:
    fixture = fixture or load_fixture()
    questions = fixture["questions"]
    dashboard_items = [item for item in questions if item.get("dashboard")]
    observed = dict(zip([item["id"] for item in dashboard_items], run_dashboard([item["question"] for item in dashboard_items], html_path)))
    rows = []
    for item in questions:
        row = {"id": item["id"], "group": item["group"], "question": item["question"]}
        if item.get("cli"):
            row["cli"] = score_cli(item)
        if item.get("dashboard"):
            row["dashboard"] = score_dashboard(item, observed[item["id"]])
        rows.append(row)
    return {
        "fixture_version": fixture["version"],
        "summary": {"cli": summarize(rows, "cli"), "dashboard": summarize(rows, "dashboard")},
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Score assistant routing against the evaluation set.")
    parser.add_argument("--label", default="current", help="Name for the saved report, e.g. prefix or baseline")
    parser.add_argument("--show", choices=["none", "failures", "all"], default="failures")
    parser.add_argument("--fixture", default=str(FIXTURE), help="Evaluation set to score")
    parser.add_argument("--html", default=str(DASHBOARD), help="Published dashboard to score")
    args = parser.parse_args()
    report = evaluate(load_fixture(Path(args.fixture)), Path(args.html))
    report["label"] = args.label
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"assistant_eval_{args.label}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(format_summary(report))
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
