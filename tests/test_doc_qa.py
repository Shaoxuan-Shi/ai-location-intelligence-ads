from __future__ import annotations

import json
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import doc_qa  # noqa: E402
from agent_cli import run as run_agent_cli  # noqa: E402


class FakeLLM:
    """Records the prompt and returns a fixed reply; never touches the network."""

    model = "fake"

    def __init__(self, reply: dict | str) -> None:
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)
        self.calls: list[tuple[str, list[dict]]] = []

    def __call__(self, system: str, content: list[dict]) -> str:
        self.calls.append((system, content))
        return self.reply


def failing_llm(system: str, content: list[dict]) -> str:
    raise AssertionError("The language model must not be called for this request")


GROUNDED = {
    "answerable": True,
    "answer": "Huber-Ridge reaches LOOCV RMSE log 0.567 versus 0.585 for ordinary Ridge.",
    "citations": ["results_summary.md › Model Comparison", "methodology.md › Modeling Plan"],
}


class SectionAndRetrievalTests(unittest.TestCase):
    def test_every_expected_label_in_the_eval_sets_exists(self) -> None:
        labels = {section.label for section in doc_qa.load_sections()}
        for name in ["assistant_eval.json", "assistant_eval_holdout.json"]:
            fixture = json.loads((ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8"))
            for item in fixture["questions"]:
                for label in item.get("docs", {}).get("sections", []):
                    self.assertIn(label, labels, f"{item['id']}: {label}")

    def test_no_evaluation_question_appears_in_the_answer_corpus(self) -> None:
        # The answerer must not see the test questions: a copy in the docs can steer retrieval.
        normalise = lambda text: re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()
        corpus = [normalise(section.text) for section in doc_qa.load_sections()]
        for name in ["assistant_eval.json", "assistant_eval_holdout.json"]:
            fixture = json.loads((ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8"))
            for item in fixture["questions"]:
                if item["group"] == "B":
                    question = normalise(item["question"])
                    self.assertFalse(any(question in text for text in corpus), item["id"])

    def test_bm25_finds_the_roadwork_experiment(self) -> None:
        top = [section.label for section, _ in doc_qa.index().search("Why was roadwork filtering not used in production?")]
        self.assertEqual(top[0], "results_summary.md › Target and Robustness Experiment")

    def test_numbers_are_normalised(self) -> None:
        self.assertEqual(doc_qa.numbers_in("59,344 passers, 33.2% and 0.567."), {"59344", "33.2", "0.567"})


class AnswerQuestionTests(unittest.TestCase):
    def test_grounded_answer_is_returned_with_citations(self) -> None:
        result = doc_qa.answer_question("Why Huber-Ridge?", mode="full", llm=FakeLLM(GROUNDED))
        self.assertEqual(result["status"], "answered")
        self.assertEqual([c["label"] for c in result["citations"]], GROUNDED["citations"])
        self.assertTrue(result["grounding"]["passed"])

    def test_number_missing_from_cited_sections_is_withheld(self) -> None:
        reply = {**GROUNDED, "answer": "Huber-Ridge reaches RMSE log 0.412."}
        result = doc_qa.answer_question("Why Huber-Ridge?", mode="full", llm=FakeLLM(reply))
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual(result["reason"], "ungrounded")
        self.assertEqual(result["grounding"]["unsupported_numbers"], ["0.412"])

    def test_withheld_answer_records_which_numbers_failed(self) -> None:
        reply = {**GROUNDED, "answer": "Huber-Ridge reaches RMSE log 0.412."}
        result = doc_qa.answer_question("Why Huber-Ridge?", mode="full", llm=FakeLLM(reply))
        self.assertEqual(result["unsupported_numbers"], ["0.412"])
        self.assertNotIn("0.412", result["detail"])
        self.assertEqual(result["draft_citations"], GROUNDED["citations"])

    def test_reply_that_is_not_json_is_retried_once(self) -> None:
        class FlakyLLM(FakeLLM):
            def __call__(self, system: str, content: list[dict]) -> str:
                self.calls.append((system, content))
                return "Sorry, here is the answer in prose." if len(self.calls) == 1 else self.reply

        flaky = FlakyLLM(GROUNDED)
        result = doc_qa.answer_question("Why Huber-Ridge?", mode="full", llm=flaky)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(len(flaky.calls), 2)

    def test_two_bad_replies_give_up_without_an_answer(self) -> None:
        result = doc_qa.answer_question("Why Huber-Ridge?", mode="full", llm=FakeLLM("no json here"))
        self.assertEqual(result["reason"], "api_error")

    def test_invented_citation_labels_are_dropped(self) -> None:
        reply = {**GROUNDED, "citations": ["made_up.md › Secret"]}
        result = doc_qa.answer_question("Why Huber-Ridge?", mode="full", llm=FakeLLM(reply))
        self.assertEqual(result["reason"], "ungrounded")

    def test_unanswerable_question_returns_not_in_docs(self) -> None:
        reply = {"answerable": False, "answer": "", "citations": []}
        result = doc_qa.answer_question("What's the weather?", mode="full", llm=FakeLLM(reply))
        self.assertEqual(result["reason"], "not_in_docs")

    def test_missing_key_degrades_without_a_call(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            result = doc_qa.answer_question("Which features does the model use?")
        self.assertEqual(result["reason"], "no_api_key")

    def test_full_mode_sends_all_sections_and_rag_sends_three(self) -> None:
        full, rag = FakeLLM(GROUNDED), FakeLLM(GROUNDED)
        doc_qa.answer_question("Why Huber-Ridge?", mode="full", llm=full)
        doc_qa.answer_question("Why Huber-Ridge?", mode="rag", llm=rag)
        full_context = full.calls[0][1][0]
        rag_context = rag.calls[0][1][0]
        self.assertEqual(full_context["text"].count("<section "), len(doc_qa.index().sections))
        self.assertIn("cache_control", full_context)
        self.assertEqual(rag_context["text"].count("<section "), doc_qa.RAG_TOP_K)
        self.assertEqual(full.calls[0][0], rag.calls[0][0])


class CliIntegrationTests(unittest.TestCase):
    def test_documentation_question_returns_doc_answer(self) -> None:
        result = run_agent_cli("Why is Huber-Ridge used instead of ordinary Ridge?", llm=FakeLLM(GROUNDED))
        self.assertEqual(result["kind"], "doc_answer")
        self.assertNotIn("candidate", result)

    def test_withheld_draft_never_reaches_cli_output(self) -> None:
        reply = {**GROUNDED, "answer": "Huber-Ridge reaches RMSE log 0.412."}
        result = run_agent_cli("Why is Huber-Ridge used instead of ordinary Ridge?", llm=FakeLLM(reply))
        self.assertEqual(result["kind"], "out_of_scope")
        self.assertNotIn("draft", result["doc_qa"])
        self.assertNotIn("0.412", json.dumps(result))

    def test_tool_requests_never_call_the_model(self) -> None:
        for query in ["Estimate 52.3731 4.8922", "Build a strict tourism top 3 shortlist", "What is the model's overall error?"]:
            run_agent_cli(query, llm=failing_llm)

    def test_unsupported_request_cites_documentation_without_a_model_call(self) -> None:
        result = run_agent_cli("Why can't the model estimate CPM?", llm=failing_llm)
        self.assertEqual(result["kind"], "unsupported_decision")
        self.assertIn("architecture.md › Data boundaries", [source["label"] for source in result["sources"]])


if __name__ == "__main__":
    unittest.main()
