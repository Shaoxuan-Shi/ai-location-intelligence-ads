from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import agent_cli  # noqa: E402
from doc_qa import DocQAError  # noqa: E402
from llm_router import RouterError, parse_choice, system_prompt  # noqa: E402


def fake(choice: dict | str):
    """A stand-in model that always returns the same routing reply."""
    reply = choice if isinstance(choice, str) else json.dumps(choice)

    def call(system: str, content: list[dict]) -> str:
        return reply

    return call


class ParseChoiceTests(unittest.TestCase):
    def test_unknown_tool_is_rejected(self) -> None:
        with self.assertRaises(RouterError):
            parse_choice('{"tool": "book_screen", "args": {}}')

    def test_arguments_are_restricted_to_known_values(self) -> None:
        choice = parse_choice(
            '{"tool": "build_shortlist", "args": {"objective": "luxury", "evidence_policy": "strict", "size": 40}}'
        )
        self.assertEqual(choice["args"], {"evidence_policy": "strict", "fields": []})

    def test_decline_needs_a_known_field(self) -> None:
        with self.assertRaises(RouterError):
            parse_choice('{"tool": "decline_unsupported", "args": {"fields": ["weather"]}}')

    def test_reply_without_json_is_rejected(self) -> None:
        with self.assertRaises(RouterError):
            parse_choice("I would use the shortlist tool.")


class DispatchTests(unittest.TestCase):
    def run_llm(self, query: str, choice: dict) -> dict:
        return agent_cli.run(query, llm=fake(choice), router="llm")

    def test_shortlist_uses_the_model_arguments(self) -> None:
        result = self.run_llm(
            "I need four sites for visitors, nothing risky",
            {"tool": "build_shortlist", "args": {"objective": "tourism", "evidence_policy": "strict", "size": 4}},
        )
        self.assertEqual(result["kind"], "campaign_shortlist")
        self.assertEqual(result["brief"], {"objective": "tourism", "evidence_policy": "strict", "shortlist_size": 4})
        self.assertEqual(result["router"]["mode"], "llm")

    def test_coordinates_come_from_the_request_text(self) -> None:
        result = self.run_llm("Order 52.3731 4.8922 and 52.3780 4.9000", {"tool": "rank_coordinates", "args": {}})
        self.assertEqual(result["kind"], "candidate_ranking")
        self.assertEqual(result["candidate_count"], 2)

    def test_ranking_without_two_coordinates_falls_back_to_the_rules(self) -> None:
        result = self.run_llm("Rank the best retail sites", {"tool": "rank_coordinates", "args": {}})
        self.assertEqual(result["router"]["mode"], "regex_fallback")
        self.assertEqual(result["kind"], "campaign_shortlist")

    def test_ambiguous_anchor_name_is_not_resolved_by_the_model(self) -> None:
        result = self.run_llm(
            "How busy is Oudezijds Voorburgwal?", {"tool": "evaluate_anchor", "args": {"name": "Oudezijds Voorburgwal"}}
        )
        self.assertEqual(result["kind"], "ambiguous_reference")

    def test_decline_reports_the_chosen_fields_and_sources(self) -> None:
        result = self.run_llm(
            "Is Damstraat busy on Saturday afternoons?",
            {"tool": "decline_unsupported", "args": {"fields": ["live_or_hourly_traffic"]}},
        )
        self.assertEqual(result["kind"], "unsupported_decision")
        self.assertEqual(result["unsupported_fields"], ["live_or_hourly_traffic"])
        self.assertTrue(result["sources"])
        self.assertNotIn("candidate", result)

    def test_out_of_scope_makes_no_documentation_call(self) -> None:
        calls = []

        def model(system: str, content: list[dict]) -> str:
            calls.append(system)
            return '{"tool": "out_of_scope", "args": {}}'

        result = agent_cli.run("Tell me about tulips", llm=model, router="llm")
        self.assertEqual(result["kind"], "out_of_scope")
        self.assertEqual(len(calls), 1)

    def test_api_failure_falls_back_to_the_rules(self) -> None:
        def broken(system: str, content: list[dict]) -> str:
            raise DocQAError("API error 529")

        result = agent_cli.run("Estimate 52.3731 4.8922", llm=broken, router="llm")
        self.assertEqual(result["kind"], "location_evaluation")
        self.assertEqual(result["router"], {"mode": "regex_fallback", "reason": "API error 529"})

    def test_no_api_key_falls_back_to_the_rules(self) -> None:
        with mock.patch.dict(os.environ, {"ZAP_DOC_QA_OFFLINE": "1"}):
            result = agent_cli.run("Build a strict tourism top 3 shortlist", router="llm")
        self.assertEqual(result["kind"], "campaign_shortlist")
        self.assertEqual(result["router"]["mode"], "regex_fallback")

    def test_regex_is_the_default_router(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ZAP_ROUTER", None)
            result = agent_cli.run("Estimate 52.3731 4.8922")
        self.assertNotIn("router", result)


class PromptLeakageTests(unittest.TestCase):
    def test_router_prompt_contains_no_evaluation_question(self) -> None:
        names = [str(row["name"]) for row in agent_cli.load_runtime_bundle()["anchors"]]
        prompt = system_prompt(names).lower()
        for fixture in ["assistant_eval.json", "assistant_eval_holdout.json"]:
            questions = json.loads((ROOT / "tests" / "fixtures" / fixture).read_text(encoding="utf-8"))["questions"]
            for item in questions:
                self.assertNotIn(item["question"].lower(), prompt, item["id"])


if __name__ == "__main__":
    unittest.main()
