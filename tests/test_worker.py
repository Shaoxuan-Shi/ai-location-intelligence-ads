from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_worker_assets  # noqa: E402
import doc_qa  # noqa: E402
from llm_router import RouterError, parse_choice  # noqa: E402
import dashboard_router  # noqa: E402

NODE = shutil.which("node")
LOGIC = (ROOT / "worker" / "src" / "logic.js").as_uri()


def run_node(script: str, payload: object) -> object:
    completed = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    return json.loads(completed.stdout)


def run_worker(scenario: dict) -> dict:
    completed = subprocess.run(
        [NODE, str(ROOT / "tests" / "worker_harness.mjs")],
        input=json.dumps(scenario),
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    return json.loads(completed.stdout)


class AssetTests(unittest.TestCase):
    def test_worker_assets_are_current(self) -> None:
        stored = (ROOT / "worker" / "src" / "assets.json").read_text(encoding="utf-8")
        self.assertEqual(stored, build_worker_assets.render(), "Run python3 src/build_worker_assets.py")

    def test_dashboard_prompt_contains_no_evaluation_question(self) -> None:
        prompt = dashboard_router.system_prompt().lower()
        for fixture in ["assistant_eval.json", "assistant_eval_holdout.json"]:
            for item in json.loads((ROOT / "tests" / "fixtures" / fixture).read_text(encoding="utf-8"))["questions"]:
                self.assertNotIn(item["question"].lower(), prompt, item["id"])

    def test_every_dashboard_tool_has_a_route(self) -> None:
        self.assertEqual(set(dashboard_router.TOOLS), set(dashboard_router.ROUTES))


@unittest.skipIf(NODE is None, "Node.js is not installed")
class ParityTests(unittest.TestCase):
    """The Worker's JavaScript must behave like the Python the evaluator scores."""

    REPLIES = [
        '{"tool": "build_shortlist", "args": {"objective": "tourism", "evidence_policy": "strict", "size": "4"}}',
        'Sure. {"tool": "rank_coordinates", "args": {"objective": "luxury", "size": 40}} Done.',
        '{"tool": "decline_unsupported", "args": {"fields": ["price_or_cpm", "weather"]}}',
        '{"tool": "decline_unsupported", "args": {"fields": "audience_demographics"}}',
        '{"tool": "decline_unsupported", "args": {"fields": ["weather"]}}',
        '{"tool": "out_of_scope"}',
        '{"tool": "out_of_scope", "args": []}',
        '{"tool": "out_of_scope", "args": ["x"]}',
        '{"tool": "book_screen", "args": {}}',
        '{"tool": "build_shortlist", "args": {"size": 3.9}}',
        "no json here",
        '{"tool": "save_current_candidate", "args": {"name": "  Damrak  "}}',
    ]

    def python_choice(self, text: str) -> dict:
        try:
            return {"ok": parse_choice(text, dashboard_router.TOOLS)}
        except RouterError:
            return {"error": True}

    def test_router_reply_parsing_matches(self) -> None:
        router = json.loads((ROOT / "worker" / "src" / "assets.json").read_text(encoding="utf-8"))["router"]
        script = (
            f"import {{parseChoice}} from '{LOGIC}';"
            "import {readFileSync} from 'node:fs';"
            "const {replies, router} = JSON.parse(readFileSync(0, 'utf8'));"
            "console.log(JSON.stringify(replies.map(text => { try { return {ok: parseChoice(text, router)}; }"
            " catch { return {error: true}; } })));"
        )
        observed = run_node(script, {"replies": self.REPLIES, "router": router})
        self.assertEqual(observed, [self.python_choice(text) for text in self.REPLIES])

    def test_grounding_and_formatting_match(self) -> None:
        sections = [{"label": s.label, "text": s.text} for s in doc_qa.index().sections]
        answers = [
            "RMSE log is 0.567 and rank correlation 0.874 across 25 anchors.",
            "The range is an approximate 80% interval; 2,017 weekly rows from 2023-01-02.",
            "Nothing numeric here.",
            "Error of 12.5% and 1,234,567 passers.",
        ]
        script = (
            f"import {{groundingCheck, excerpt, formatContext, numbersIn}} from '{LOGIC}';"
            "import {readFileSync} from 'node:fs';"
            "const {sections, answers} = JSON.parse(readFileSync(0, 'utf8'));"
            "console.log(JSON.stringify({"
            " numbers: sections.map(s => [...numbersIn(s.text)].sort()),"
            " excerpts: sections.map(s => excerpt(s.text)),"
            " context: formatContext(sections),"
            " grounding: answers.map(a => groundingCheck(a, sections.slice(0, 12)))}));"
        )
        observed = run_node(script, {"sections": sections, "answers": answers})
        python_sections = doc_qa.index().sections
        self.assertEqual(observed["numbers"], [sorted(doc_qa.numbers_in(s.text)) for s in python_sections])
        self.assertEqual(observed["excerpts"], [doc_qa.excerpt(s.text) for s in python_sections])
        self.assertEqual(observed["context"], doc_qa.format_context(python_sections))
        self.assertEqual(
            observed["grounding"], [doc_qa.grounding_check(a, python_sections[:12]) for a in answers]
        )


@unittest.skipIf(NODE is None, "Node.js is not installed")
class DashboardPlanTests(unittest.TestCase):
    def test_browser_plan_for_each_tool_scores_as_the_evaluator_assumes(self) -> None:
        import assistant_eval

        html = (ROOT / "app" / "dashboard_agent.html").read_text(encoding="utf-8")
        code = "\n".join(assistant_eval.extract_function(html, name) for name in ["briefFromChoice", "planFromChoice"])
        script = (
            "import {readFileSync} from 'node:fs';"
            "const tools = JSON.parse(readFileSync(0, 'utf8'));"
            + code
            + "let lastAgentRun = null; const first = tools.map(tool => planFromChoice({tool, args: {fields: ['price_or_cpm']}}, 'q'));"
            "lastAgentRun = {}; const second = tools.map(tool => planFromChoice({tool, args: {}}, 'q'));"
            "console.log(JSON.stringify({first, second}));"
        )
        tools = list(dashboard_router.TOOLS)
        plans = run_node(script, tools)
        for key in ["first", "second"]:
            routes = {tool: assistant_eval.dashboard_route(plan) for tool, plan in zip(tools, plans[key])}
            self.assertEqual(routes, dashboard_router.ROUTES)

    def test_model_brief_reaches_the_browser_tools(self) -> None:
        import assistant_eval

        html = (ROOT / "app" / "dashboard_agent.html").read_text(encoding="utf-8")
        code = "\n".join(assistant_eval.extract_function(html, name) for name in ["briefFromChoice", "planFromChoice"])
        script = (
            "let lastAgentRun = null;" + code
            + "console.log(JSON.stringify([planFromChoice({tool: 'build_shortlist', args: {objective: 'retail', evidence_policy: 'strict', size: 4}}, 'q'),"
            " planFromChoice({tool: 'rank_coordinates', args: {objective: 'tourism'}}, 'q')]));"
        )
        shortlist, ranking = run_node(script, None)
        self.assertEqual(shortlist[0], {"tool": "set_campaign_brief", "args": {"objective": "retail", "evidencePolicy": "strict", "shortlistSize": 4}})
        self.assertEqual(ranking[0]["args"]["brief"], {"objective": "tourism"})


def doc_reply(answer: str, citations: list[str], answerable: bool = True) -> dict:
    return {"text": json.dumps({"answerable": answerable, "answer": answer, "citations": citations})}


@unittest.skipIf(NODE is None, "Node.js is not installed")
class WorkerFlowTests(unittest.TestCase):
    def test_tool_choice_is_returned(self) -> None:
        out = run_worker({"requests": [{}], "model_replies": [{"text": '{"tool": "out_of_scope", "args": {}}'}]})
        result = out["results"][0]
        self.assertEqual(result["status"], 200)
        self.assertEqual(result["cors"], "https://shaoxuan-shi.github.io")
        self.assertEqual(result["body"], {"fallback": False, "tool": "out_of_scope", "args": {"fields": []}})

    def test_grounded_documentation_answer_is_returned_with_citations(self) -> None:
        section = next(s for s in doc_qa.index().sections if "0.874" in s.text)
        out = run_worker(
            {
                "requests": [{}],
                "model_replies": [
                    {"text": '{"tool": "answer_from_docs", "args": {}}'},
                    doc_reply("Rank correlation is 0.874.", [section.label, "made-up › label"]),
                ],
            }
        )
        doc = out["results"][0]["body"]["doc"]
        self.assertEqual(doc["status"], "answered")
        self.assertEqual([c["label"] for c in doc["citations"]], [section.label])
        self.assertEqual(out["calls"]["model"], 2)

    def test_ungrounded_draft_never_leaves_the_worker(self) -> None:
        section = doc_qa.index().sections[5]
        out = run_worker(
            {
                "requests": [{}],
                "model_replies": [
                    {"text": '{"tool": "answer_from_docs", "args": {}}'},
                    doc_reply("Weekly passers rose by 987654 last year.", [section.label]),
                ],
            }
        )
        body = out["results"][0]["body"]
        self.assertEqual(body["doc"], {"status": "no_answer", "reason": "ungrounded"})
        self.assertNotIn("987654", json.dumps(body))

    def test_other_origins_get_no_model_call(self) -> None:
        out = run_worker({"requests": [{"origin": "https://evil.example"}]})
        self.assertEqual(out["results"][0]["status"], 403)
        self.assertIsNone(out["results"][0]["cors"])
        self.assertEqual(out["calls"], {"turnstile": 0, "model": 0, "systems": []})

    def test_long_questions_are_refused_before_the_bot_check(self) -> None:
        out = run_worker({"requests": [{"body": {"question": "x" * 501, "token": "tok"}}]})
        self.assertEqual(out["results"][0]["status"], 413)
        self.assertEqual(out["calls"]["turnstile"], 0)

    def test_failed_bot_check_gets_no_model_call(self) -> None:
        out = run_worker({"requests": [{}], "turnstile_ok": False})
        self.assertEqual(out["results"][0]["body"], {"fallback": True, "reason": "bot_check_failed"})
        self.assertEqual(out["calls"]["model"], 0)

    def test_sixth_question_in_a_minute_is_rate_limited(self) -> None:
        replies = [{"text": '{"tool": "out_of_scope", "args": {}}'}] * 5
        out = run_worker({"requests": [{}] * 6, "model_replies": replies})
        self.assertEqual([r["status"] for r in out["results"]], [200] * 5 + [429])
        self.assertEqual(out["results"][5]["body"]["reason"], "rate_limited")

    def test_daily_limit_stops_model_calls(self) -> None:
        replies = [{"text": '{"tool": "out_of_scope", "args": {}}'}] * 2
        out = run_worker({"requests": [{}] * 3, "model_replies": replies, "daily_limit": 2})
        self.assertEqual(out["results"][2]["body"], {"fallback": True, "reason": "daily_limit"})
        self.assertEqual(out["calls"]["model"], 2)

    def test_api_errors_send_the_dashboard_back_to_its_rules(self) -> None:
        out = run_worker({"requests": [{}], "model_replies": [{"status": 500}, {"status": 500}]})
        self.assertEqual(out["results"][0]["status"], 502)
        self.assertEqual(out["results"][0]["body"], {"fallback": True, "reason": "model_error"})

    def test_preflight_is_answered_for_the_dashboard_origin_only(self) -> None:
        out = run_worker({"requests": [{"method": "OPTIONS"}, {"method": "OPTIONS", "origin": "https://evil.example"}]})
        self.assertEqual([r["status"] for r in out["results"]], [204, 403])
        self.assertEqual(out["results"][0]["cors"], "https://shaoxuan-shi.github.io")


if __name__ == "__main__":
    unittest.main()
