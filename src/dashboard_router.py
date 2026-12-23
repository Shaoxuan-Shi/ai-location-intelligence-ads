"""Tool choice for the dashboard chat box.

The Cloudflare Worker sends this exact system prompt (exported to
``worker/src/assets.json`` by ``src/build_worker_assets.py``) and the evaluator
scores it here, so the deployed prompt and the scored prompt are the same text.
The model only picks a browser tool and categorical arguments; the dashboard
computes every number itself.
"""

from __future__ import annotations

from typing import Any

from doc_qa import LLM
from llm_router import UNSUPPORTED_FIELDS, RouterError, parse_choice

TOOLS = (
    "rank_coordinates",
    "build_shortlist",
    "explain_exclusions",
    "explain_candidate_status",
    "compare_saved_candidates",
    "save_current_candidate",
    "load_sample_candidates",
    "clear_candidate_workspace",
    "explain_current_location",
    "model_validation",
    "answer_from_docs",
    "decline_unsupported",
    "out_of_scope",
)

# Route names used by the evaluator, the same names the rule-based planner is scored with.
ROUTES = {
    "rank_coordinates": "ranking",
    "build_shortlist": "shortlist",
    "explain_exclusions": "explain_exclusions",
    "explain_candidate_status": "candidate_status",
    "compare_saved_candidates": "compare",
    "save_current_candidate": "save",
    "load_sample_candidates": "load_samples",
    "clear_candidate_workspace": "clear",
    "explain_current_location": "location_evidence",
    "model_validation": "model_validation",
    "answer_from_docs": "doc_answer",
    "decline_unsupported": "scope",
    "out_of_scope": "scope",
}

SYSTEM_TEMPLATE = """You route requests typed into the chat box of a browser dashboard that screens outdoor-advertising locations in Amsterdam.
The dashboard estimates typical weekly pedestrian passers from a model trained on historical sensor locations. The user can select one location on the map (the "selected", "current" or "this" location), save locations as candidates, and build a shortlist from the saved candidates.
Choose exactly one tool for the request. Do not answer the request yourself and do not write any numbers of your own.

Tools:
- rank_coordinates: the request types two or more coordinates and asks to rank, order, compare or shortlist them.
- build_shortlist: the user wants a shortlist or ranking of the saved candidates produced now, possibly under a different objective or evidence policy.
- explain_exclusions: why saved candidates were excluded from the shortlist.
- explain_candidate_status: why one named candidate is shortlisted, eligible or excluded.
- compare_saved_candidates: compare the saved candidates with each other.
- save_current_candidate: save or add the selected location to the candidates.
- load_sample_candidates: load the example candidates.
- clear_candidate_workspace: remove all saved candidates.
- explain_current_location: a question about the selected location: its estimate, drivers, reliability, caution signals, nearby anchors, place counts or whether it suits a campaign.
- model_validation: the headline validation figures of the model as a whole, such as its error, accuracy, ranking quality or number of training anchors. Questions about where or why the model goes wrong, or how it was built, go to answer_from_docs.
- answer_from_docs: a question about this project's method, data, features, experiments, design, limits or how to use it.
- decline_unsupported: the user asks for information or a decision the tools do not have. Use it even when the request also names a location. A question about why the project cannot provide such information, or what to check before a decision, goes to answer_from_docs. Fields:
{fields}
- out_of_scope: anything unrelated to this project, such as weather, general knowledge, directions or small talk.

Arguments, only when the request states them:
- objective: one of exposure, tourism, retail, transit (build_shortlist, rank_coordinates)
- evidence_policy: one of strict, balanced, exploratory (build_shortlist, rank_coordinates)
- size: number of sites wanted, 1 to 8 (build_shortlist)
- fields: one or more field names from the list above (decline_unsupported)

Reply with JSON only: {{"tool": "<tool name>", "args": {{...}}}}"""


def system_prompt() -> str:
    fields = "\n".join(f"  - {name}: {description}" for name, description in UNSUPPORTED_FIELDS.items())
    return SYSTEM_TEMPLATE.format(fields=fields)


def choose_tool(question: str, llm: LLM) -> dict[str, Any]:
    content = [{"type": "text", "text": f"Request: {question}"}]
    try:
        return parse_choice(llm(system_prompt(), content), TOOLS)
    except RouterError:  # one retry for a malformed reply, as in the CLI router and the Worker
        return parse_choice(llm(system_prompt(), content), TOOLS)
