from __future__ import annotations

import sys
import os
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_cli import find_anchor, run as run_agent_cli  # noqa: E402
from assistant_eval import evaluate, run_dashboard  # noqa: E402
from runtime_engine import load_runtime_bundle  # noqa: E402
from doc_qa import DocQAError  # noqa: E402
from shortlist import parse_campaign_brief  # noqa: E402


def offline_llm(system: str, content: list[dict]) -> str:
    """Behave as if the API were unreachable, so tests never use a real key."""
    raise DocQAError("offline test")


class CliRoutingTests(unittest.TestCase):
    def test_unrecognised_question_is_out_of_scope_not_a_shortlist(self) -> None:
        result = run_agent_cli("What's the weather in Amsterdam today?", llm=offline_llm)
        self.assertEqual(result["kind"], "out_of_scope")
        self.assertNotIn("selected", result)

    def test_model_level_accuracy_uses_bundled_validation(self) -> None:
        result = run_agent_cli("What is the model's overall error?")
        self.assertEqual(result["kind"], "model_validation")
        values = {row["metric"]: row["value"] for row in result["metrics"]}
        self.assertEqual(values["loocv_rmse_log"], "0.567")
        self.assertEqual(result["anchor_count"], 25)

    def test_location_reference_is_not_treated_as_model_level(self) -> None:
        self.assertEqual(run_agent_cli("How reliable is the model for Damstraat?")["kind"], "location_evaluation")

    def test_shortlist_size_accepts_number_words(self) -> None:
        self.assertEqual(parse_campaign_brief("Build a strict transit shortlist of three sites")["shortlist_size"], 3)
        self.assertEqual(parse_campaign_brief("Pick a four-site tourism list")["shortlist_size"], 4)
        self.assertEqual(parse_campaign_brief("Build a strict tourism top 3 shortlist")["shortlist_size"], 3)

    def test_generic_name_words_do_not_select_an_anchor(self) -> None:
        anchors = load_runtime_bundle()["anchors"]
        self.assertIsNone(find_anchor("Which direction should a screen face?", anchors))
        self.assertEqual(find_anchor("Evaluate Damstraat", anchors)["name"], "Damstraat")

    def test_ambiguous_anchor_name_is_not_answered_for_another_location(self) -> None:
        result = run_agent_cli("Evaluate Oudezijds Voorburgwal")
        self.assertEqual(result["kind"], "ambiguous_reference")
        self.assertEqual(len(result["matching_anchors"]), 2)
        self.assertNotIn("candidate", result)
        full = run_agent_cli("Evaluate Oudezijds Voorburgwal t.h.v. 91")
        self.assertEqual(full["candidate"]["name"], "Oudezijds Voorburgwal t.h.v. 91")

    def test_screen_direction_question_is_unsupported_not_a_traffic_estimate(self) -> None:
        result = run_agent_cli("Which direction does the Damrak screen face?")
        self.assertEqual(result["kind"], "unsupported_decision")
        self.assertIn("screen_visibility", result["unsupported_fields"])

    def test_hourly_and_availability_requests_are_unsupported(self) -> None:
        hourly = run_agent_cli("How many people pass Damstraat every hour?")
        self.assertEqual(hourly["kind"], "unsupported_decision")
        self.assertIn("live_or_hourly_traffic", hourly["unsupported_fields"])
        inventory = run_agent_cli("Is screen space available at Damrak next month?")
        self.assertIn("inventory_availability", inventory["unsupported_fields"])


class CoordinateRankingTests(unittest.TestCase):
    POINTS = "(52.376804,4.905825) (52.371722,4.898915) (52.371171,4.895482) (52.371276,4.891920) (52.372796,4.901662)"

    def test_several_coordinates_are_ranked_not_reduced_to_the_first(self) -> None:
        result = run_agent_cli("Rank these under an exploratory policy: " + self.POINTS)
        self.assertEqual(result["kind"], "candidate_ranking")
        ranked = [item["candidate"]["predicted_weekly_passers"] for item in result["ranked"]]
        self.assertEqual(len(ranked), 5)
        self.assertEqual(ranked, sorted(ranked, reverse=True))

    def test_tiers_group_candidates_that_cannot_be_told_apart(self) -> None:
        ranked = run_agent_cli("Rank under an exploratory policy: " + self.POINTS)["ranked"]
        for higher, lower in zip(ranked, ranked[1:]):
            same_tier = higher["candidate"]["predicted_weekly_passers"] <= lower["candidate"]["prediction_high"]
            self.assertEqual(lower["tier"] == higher["tier"], same_tier)

    def test_brief_filters_with_reasons(self) -> None:
        result = run_agent_cli("Retail objective with strict evidence among " + self.POINTS)
        self.assertEqual(result["brief"], {"objective": "retail", "evidence_policy": "strict"})
        self.assertEqual(len(result["ranked"]) + len(result["excluded"]), 5)
        self.assertTrue(all(item["reasons"] for item in result["excluded"]))

    def test_more_than_twelve_points_are_truncated_and_out_of_area_points_reported(self) -> None:
        points = "52.5000 4.9000 " + " ".join(f"52.3{index:02d}5 4.89" for index in range(14))
        result = run_agent_cli("Rank " + points)
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["ranked"]) + len(result["excluded"]) + len(result["outside_supported_area"]), 12)
        self.assertTrue(result["outside_supported_area"])

    def test_unsupported_request_is_still_refused_with_coordinates(self) -> None:
        self.assertEqual(run_agent_cli("What is the CPM at 52.3731 4.8922 and 52.3780 4.9000?")["kind"], "unsupported_decision")

    def test_dashboard_routes_coordinate_lists_to_ranking(self) -> None:
        observed = run_dashboard(["Compare these candidates: " + self.POINTS])[0]
        self.assertEqual([step["tool"] for step in observed["plan"]], ["rank_coordinates"])


class DashboardRoutingTests(unittest.TestCase):
    def test_ordinary_words_do_not_raise_false_boundaries(self) -> None:
        questions = [
            "what is the percentage error for this location?",
            "what is the average footfall estimate for this location?",
            "is this billboard location strong on tourism context?",
        ]
        for question, observed in zip(questions, run_dashboard(questions)):
            self.assertEqual(observed["boundary"], [], question)

    def test_model_level_questions_use_validation_tool(self) -> None:
        observed = run_dashboard(["How accurate is the model at ranking sites?"])[0]
        self.assertEqual([step["tool"] for step in observed["plan"]], ["explain_model_validation"])


class EvaluationGateTests(unittest.TestCase):
    def test_existing_features_and_refusals_have_no_wrong_routes(self) -> None:
        # Groups A (existing features) and C (refusals) are regression guards. Group B
        # misroutes are reported by the evaluation, not hidden by this test.
        report = evaluate(llm=offline_llm)
        for surface in ["cli", "dashboard"]:
            for group in ["A", "C"]:
                self.assertEqual(report["summary"][surface][group]["wrong"], 0, f"{surface} {group}")


class ReadableOutputTests(unittest.TestCase):
    def test_every_reply_kind_prints_without_json(self) -> None:
        queries = {
            "Evaluate Damstraat": "location_evaluation",
            "Build a strict tourism top 3 shortlist": "campaign_shortlist",
            "Rank 52.3731 4.8922 and 52.3780 4.9000 by footfall": "candidate_ranking",
            "Evaluate Oudezijds Voorburgwal": "ambiguous_reference",
            "What is the CPM for Damrak?": "unsupported_decision",
            "What is the model's overall error?": "model_validation",
            "Tell me a joke": "out_of_scope",
        }
        env = {**os.environ, "ZAP_DOC_QA_OFFLINE": "1"}
        for query, kind in queries.items():
            with self.subTest(kind=kind):
                done = subprocess.run(
                    [sys.executable, str(ROOT / "src" / "agent_cli.py"), query], capture_output=True, text=True, env=env
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertTrue(done.stdout.strip())


if __name__ == "__main__":
    unittest.main()
