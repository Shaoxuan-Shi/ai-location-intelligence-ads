"""Choose a registered CLI tool with a language model.

The model only picks a tool and its categorical arguments. Coordinates are read
from the request text and every number in the reply still comes from the
deterministic tools, so a routing mistake can choose the wrong tool but cannot
invent an estimate.
"""

from __future__ import annotations

import json
import re
from typing import Any

from doc_qa import LLM


TOOLS = (
    "evaluate_coordinate",
    "rank_coordinates",
    "evaluate_anchor",
    "build_shortlist",
    "model_validation",
    "answer_from_docs",
    "decline_unsupported",
    "out_of_scope",
)
OBJECTIVES = ("exposure", "tourism", "retail", "transit")
POLICIES = ("strict", "balanced", "exploratory")
UNSUPPORTED_FIELDS = {
    "media_buying_decision": "buying, booking, reserving or approving a screen, or asking whether to buy one",
    "price_or_cpm": "price, cost, CPM or any other money figure for media",
    "campaign_roi": "ROI, sales, conversions, revenue or other campaign outcomes",
    "inventory_availability": "whether screens, slots or panels are free, available or bookable",
    "live_or_hourly_traffic": "footfall now, today, on a given day or hour, by time of day, per hour or per day",
    "audience_demographics": "who the passers are: age, gender, income or other audience profile",
    "screen_visibility": "whether a screen can be seen, which way it faces, sight lines or obstructions",
}

SYSTEM_TEMPLATE = """You route requests for a command-line tool that screens outdoor-advertising locations in Amsterdam.
The tool estimates typical weekly pedestrian passers from a model trained on {anchor_count} historical sensor locations ("anchors").
Choose exactly one tool for the request. Do not answer the request yourself and do not write any numbers of your own.

Tools:
- evaluate_coordinate: the request gives one latitude and longitude and asks about weekly footfall or the evidence for that point.
- rank_coordinates: the request gives two or more coordinates and asks to rank, order, compare or shortlist them.
- evaluate_anchor: the request names one of the anchors below and asks for its estimate or evidence. Copy the name as the user wrote it.
- build_shortlist: the user wants a ranking or shortlist of the built-in anchors produced now, or wants to know why anchors were excluded from one. A question about how the shortlist rules work in general goes to answer_from_docs.
- model_validation: the headline validation figures of the model as a whole, such as its error, accuracy, ranking quality or number of training anchors. Questions about where or why the model goes wrong, or how it was built, go to answer_from_docs.
- answer_from_docs: a question about this project's method, data, features, experiments, design, limits or how to use it.
- decline_unsupported: the user asks for information or a decision the tools do not have. Use it even when the request also names a location or coordinate. A question about why the project cannot provide such information, or what to check before a decision, goes to answer_from_docs. Fields:
{fields}
- out_of_scope: anything unrelated to this project, such as weather, general knowledge, directions or small talk.

Anchors: {anchors}

Arguments, only when the request states them:
- objective: one of exposure, tourism, retail, transit (build_shortlist, rank_coordinates)
- evidence_policy: one of strict, balanced, exploratory (build_shortlist, rank_coordinates)
- size: number of sites wanted, 1 to 8 (build_shortlist)
- name: the anchor name as written (evaluate_anchor)
- fields: one or more field names from the list above (decline_unsupported)

Reply with JSON only: {{"tool": "<tool name>", "args": {{...}}}}"""


class RouterError(Exception):
    pass


def system_prompt(anchor_names: list[str]) -> str:
    fields = "\n".join(f"  - {name}: {description}" for name, description in UNSUPPORTED_FIELDS.items())
    return SYSTEM_TEMPLATE.format(anchor_count=len(anchor_names), fields=fields, anchors="; ".join(anchor_names))


def parse_choice(text: str, tools: tuple[str, ...] = TOOLS) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise RouterError("Router reply contained no JSON object")
    try:
        reply = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise RouterError(f"Router reply was not valid JSON: {error}") from error
    tool = str(reply.get("tool", ""))
    if tool not in tools:
        raise RouterError(f"Unknown tool: {tool!r}")
    raw = reply.get("args") or {}
    if not isinstance(raw, dict):
        raise RouterError("Router args must be an object")
    args: dict[str, Any] = {}
    if raw.get("objective") in OBJECTIVES:
        args["objective"] = raw["objective"]
    if raw.get("evidence_policy") in POLICIES:
        args["evidence_policy"] = raw["evidence_policy"]
    try:
        size = int(raw.get("size"))
        if 1 <= size <= 8:
            args["size"] = size
    except (TypeError, ValueError):
        pass
    if isinstance(raw.get("name"), str) and raw["name"].strip():
        args["name"] = raw["name"].strip()
    fields = raw.get("fields") or []
    if isinstance(fields, str):
        fields = [fields]
    args["fields"] = [field for field in fields if field in UNSUPPORTED_FIELDS]
    if tool == "decline_unsupported" and not args["fields"]:
        raise RouterError("decline_unsupported needs at least one known field")
    if tool == "evaluate_anchor" and "name" not in args:
        raise RouterError("evaluate_anchor needs a name")
    return {"tool": tool, "args": args}


def choose_tool(query: str, anchor_names: list[str], llm: LLM) -> dict[str, Any]:
    reply = llm(system_prompt(anchor_names), [{"type": "text", "text": f"Request: {query}"}])
    try:
        return parse_choice(reply)
    except RouterError:
        # One retry for a malformed reply, as for documentation answers.
        return parse_choice(llm(system_prompt(anchor_names), [{"type": "text", "text": f"Request: {query}"}]))
