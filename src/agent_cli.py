from __future__ import annotations

import argparse
from datetime import date
import json
import os
import re
from typing import Any

from doc_qa import LLM, DocQAError, anthropic_llm, answer_question, related_sections
from llm_router import RouterError, choose_tool
from runtime_engine import evaluate_location, load_runtime_bundle
from shortlist import build_shortlist, evidence_reasons, normalize_brief, parse_campaign_brief
from shortlist import COVERAGE_LABELS, MAX_RANKED_CANDIDATES, rank_with_tiers, training_coverage


UNSUPPORTED_PATTERNS = {
    "media_buying_decision": r"\b(?:buy|purchase|approve|book)\b",
    "price_or_cpm": r"\b(?:cpm|price|pricing|costs?)\b",
    "campaign_roi": r"\b(?:roi|return on investment|conversion|campaign lift)\b",
    "inventory_availability": (
        r"\b(?:inventory|availability|vacancy)\b"
        r"|\bavailable (?:screen|space|slot|panel)|\b(?:screen|space|slot|panel)s? (?:is |are )?available\b"
    ),
    "live_or_hourly_traffic": (
        r"\b(?:live|right now|real[ -]?time|hourly|per hour|every hour|daily traffic|per day|traffic now)\b"
    ),
    "audience_demographics": (
        r"\bdemographic|\baudience (?:profile|age|demographic|mix|composition)|\bage (?:group|profile|distribution)\b"
        r"|\bgender\b|\bincome\b"
    ),
    "screen_visibility": (
        r"\b(?:screen visibility|visibility|viewability|orientation|sight ?lines?|obstruct\w*)\b"
        r"|\bsee (?:the|this|that) (?:screen|display|billboard|panel)\b"
        r"|\b(?:screen|display|billboard|panel) (?:be )?(?:visible|seen)\b"
        r"|\bwhich (?:way|direction)\b.*\bfac(?:e|es|ing)\b|\b(?:screen|display) (?:direction|facing)\b"
    ),
}

SHORTLIST_PATTERN = (
    r"\b(?:recommend|shortlist|rank|ranking|top \d|top (?:one|two|three|four|five|six|seven|eight)"
    r"|best (?:candidates?|sites?|locations?)|excluded|exclusions?)\b"
)
LOCATION_REFERENCE_PATTERN = r"\b(?:this|selected|current) (?:location|site|candidate|point|screen|estimate|prediction)\b|\bhere\b"
MODEL_METRIC_PATTERN = r"error|accura|rmse|mape|reliab|precis|\brank|trained|how many anchors|validat"
GENERIC_ANCHOR_TOKENS = {"direction", "neutral", "boulevard"}
SUPPORTED_REQUESTS = [
    "Evaluate an Amsterdam coordinate, e.g. 'Estimate 52.3731 4.8922'.",
    "Rank up to 12 coordinates, e.g. 'Rank 52.3731 4.8922 and 52.3780 4.9000 for retail'.",
    "Evaluate a training anchor by name, e.g. 'Evaluate Damstraat'.",
    "Build a campaign shortlist, e.g. 'Build a strict tourism top 3 shortlist'.",
    "Report model-level validation, e.g. 'What is the model's overall error?'.",
    "Answer questions about method and limits from the documentation (needs ANTHROPIC_API_KEY).",
]
DOCUMENTATION_INDEX = [
    "README.md: overview, key results, limits",
    "docs/methodology.md: target, features, reliability evidence",
    "docs/model_card.md: intended use, risks, missing decision inputs",
    "docs/results_summary.md: model comparison, experiments, failure cases",
    "docs/architecture.md: components, bounded agent, evidence rules",
]
DOC_QA_MODES = ("full", "rag")

MISSING_INPUTS = {
    "media_buying_decision": ["price and contract terms", "inventory availability", "screen-level field validation"],
    "price_or_cpm": ["media price", "booked impressions or a defensible exposure denominator"],
    "campaign_roi": ["campaign cost", "conversion outcome", "causal measurement design"],
    "inventory_availability": ["current ZAP inventory and booking calendar"],
    "live_or_hourly_traffic": ["current or hourly pedestrian-count feed"],
    "audience_demographics": ["privacy-safe audience or survey data"],
    "screen_visibility": ["screen orientation, sight line, obstruction, and viewing-distance observations"],
}


def unsupported_fields(query: str) -> list[str]:
    return [name for name, pattern in UNSUPPORTED_PATTERNS.items() if re.search(pattern, query.lower())]


def unsupported_response(query: str, bundle: dict[str, Any], fields: list[str] | None = None) -> dict[str, Any] | None:
    fields = unsupported_fields(query) if fields is None else fields
    if not fields:
        return None
    missing = []
    for field in fields:
        for item in MISSING_INPUTS[field]:
            if item not in missing:
                missing.append(item)
    return {
        "kind": "unsupported_decision",
        "decision_status": "not_buy_ready",
        "boundary": "The current model cannot answer this request and no estimate or shortlist was generated.",
        "unsupported_fields": fields,
        "missing_inputs": missing,
        "allowed_next_steps": [
            "Use the model only to prioritize candidates for field validation.",
            "Collect the missing operational inputs before making a media-buying decision.",
            "Use a current pedestrian-count source for live or hourly traffic questions.",
        ],
        "runtime": bundle.get("runtime", {}),
        "sources": related_sections(query, k=2),
    }


def extract_coordinates(query: str) -> list[tuple[float, float]]:
    """Every distinct latitude-longitude pair near Amsterdam, in the order written."""
    numbers = [float(item) for item in re.findall(r"-?\d+\.\d+", query)]
    pairs: list[tuple[float, float]] = []
    index = 0
    while index < len(numbers) - 1:
        lat, lon = numbers[index], numbers[index + 1]
        if 52.0 <= lat <= 52.6 and 4.5 <= lon <= 5.3:
            if (lat, lon) not in pairs:
                pairs.append((lat, lon))
            index += 2
        else:
            index += 1
    return pairs


def ranking_response(
    query: str, points: list[tuple[float, float]], bundle: dict[str, Any], brief: dict[str, Any] | None = None
) -> dict[str, Any]:
    candidates, outside_area = [], []
    for number, (lat, lon) in enumerate(points[:MAX_RANKED_CANDIDATES], start=1):
        name = f"Point {number} ({lat:.5f}, {lon:.5f})"
        try:
            candidates.append(evaluate_location(lat, lon, name, bundle=bundle))
        except ValueError:
            outside_area.append(name)
    result = rank_with_tiers(candidates, brief or parse_campaign_brief(query))
    return {
        "kind": "candidate_ranking",
        "decision_status": "screening_only",
        "boundary": (
            "Order of predicted typical weekly passers for screening, not a media-buying recommendation. "
            "Candidates in the same tier cannot be told apart: each estimate lies inside the next one's interval."
        ),
        "brief": {key: result["brief"][key] for key in ["objective", "evidence_policy"]},
        "candidate_count": len(points),
        "truncated": len(points) > MAX_RANKED_CANDIDATES,
        "max_candidates": MAX_RANKED_CANDIDATES,
        "ranked": [
            {"rank": item["rank"], "tier": item["tier"], "candidate": public_candidate(item["candidate"])}
            for item in result["ranked"]
        ],
        "excluded": [
            {
                "name": item["candidate"]["name"],
                "predicted_weekly_passers": round(item["candidate"]["predicted_weekly_passers"]),
                "reasons": item["reasons"],
            }
            for item in result["excluded"]
        ],
        "outside_supported_area": outside_area,
        "runtime": bundle.get("runtime", {}),
    }


def extract_lat_lon(query: str) -> tuple[float, float] | None:
    numbers = [float(item) for item in re.findall(r"-?\d+\.\d+", query)]
    for index in range(len(numbers) - 1):
        lat, lon = numbers[index], numbers[index + 1]
        if 52.0 <= lat <= 52.6 and 4.5 <= lon <= 5.3:
            return lat, lon
    return None


def anchor_tokens(name: str) -> set[str]:
    """Distinctive words of an anchor name: long words and house numbers, minus generic words."""
    return {
        token
        for token in re.findall(r"[a-z0-9]+", name.lower())
        if (len(token) >= 5 or token.isdigit()) and token not in GENERIC_ANCHOR_TOKENS
    }


def find_anchors(query: str, anchors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the best-matching anchors: one for a clear reference, several if it is ambiguous.

    A full name wins outright. Otherwise the anchors sharing the most distinctive
    words with the query are returned; a house number alone never selects one.
    """
    q = query.lower()
    exact = [anchor for anchor in anchors if str(anchor["name"]).lower() in q]
    if exact:
        return [max(exact, key=lambda row: len(str(row["name"])))]
    query_tokens = set(re.findall(r"[a-z0-9]+", q))
    scored = []
    for anchor in anchors:
        shared = anchor_tokens(str(anchor["name"])) & query_tokens
        if any(not token.isdigit() for token in shared):
            scored.append((len(shared), anchor))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    return [anchor for score, anchor in scored if score == best]


def find_anchor(query: str, anchors: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The single anchor a query names, or None when there is none or the name is ambiguous."""
    matches = find_anchors(query, anchors)
    return matches[0] if len(matches) == 1 else None


def is_model_level_question(query: str) -> bool:
    q = query.lower()
    if not re.search(r"\bmodel\b|\bmodel's\b", q) or re.search(LOCATION_REFERENCE_PATTERN, q):
        return False
    return bool(re.search(MODEL_METRIC_PATTERN, q))


def model_validation_response(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "model_validation",
        "anchor_count": len(bundle["anchors"]),
        "metrics": bundle.get("validationSummary", []),
        "interpretation": (
            "The model is useful for relative screening and ranking but is not precise enough to replace fieldwork."
        ),
        "boundary": "Model-level leave-one-anchor-out validation; evaluate a coordinate for location-specific evidence.",
        "runtime": bundle.get("runtime", {}),
    }


def out_of_scope_response(
    bundle: dict[str, Any], doc_result: dict[str, Any] | None = None, include_review: bool = False
) -> dict[str, Any]:
    """include_review adds a withheld draft for evaluation only; it never reaches the CLI output."""
    response = {
        "kind": "out_of_scope",
        "boundary": "This request is outside what the Amsterdam screening tools can answer; nothing was estimated.",
        "supported_requests": SUPPORTED_REQUESTS,
        "documentation": DOCUMENTATION_INDEX,
        "runtime": bundle.get("runtime", {}),
    }
    if doc_result is not None:
        keys = ["mode", "reason", "detail"] + (["draft", "draft_citations", "unsupported_numbers"] if include_review else [])
        response["doc_qa"] = {key: doc_result[key] for key in keys if key in doc_result}
    return response


def doc_answer_response(result: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "doc_answer",
        "answer": result["answer"],
        "citations": result["citations"],
        "mode": result["mode"],
        "model": result["model"],
        "grounding": result["grounding"],
        "boundary": "Answer drawn only from the cited project documentation; it contains no new location estimate.",
        "runtime": bundle.get("runtime", {}),
    }


def public_candidate(row: dict[str, Any]) -> dict[str, Any]:
    runtime = row.get("runtime", {})
    data_as_of = runtime.get("data_as_of")
    data_age_days = None
    if data_as_of:
        try:
            data_age_days = (date.today() - date.fromisoformat(data_as_of)).days
        except ValueError:
            data_age_days = None
    policy_results = {}
    for policy in ["strict", "balanced", "exploratory"]:
        reasons = evidence_reasons(row, normalize_brief({"evidence_policy": policy}))
        policy_results[policy] = {"passes": not reasons, "reasons": reasons}
    strict_passes = policy_results["strict"]["passes"]
    return {
        "name": row["name"],
        "lat": row["lat"],
        "lon": row["lon"],
        "predicted_weekly_passers": round(row["predicted_weekly_passers"]),
        "prediction_low": round(row["prediction_low"]),
        "prediction_high": round(row["prediction_high"]),
        "interval_coverage": row["interval_coverage"],
        "interval_method": row["interval_method"],
        "interval_width_ratio": round(row["interval_width_ratio"], 3),
        "retail_percentile": row["retail_percentile"],
        "horeca_percentile": row["horeca_percentile"],
        "transit_percentile": row["transit_percentile"],
        "tourism_percentile": row["tourism_percentile"],
        "similar_anchor_validation_error_pct": round(row["similar_anchor_validation_error"] * 100, 1),
        "historical_spread_pct": round(row["comparable_anchor_variability"] * 100, 1),
        "outside_feature_count": row["outside_feature_count"],
        "feature_support_count": row["feature_support_count"],
        "training_coverage": training_coverage(row["joint_feature_similarity_percentile"]),
        "shopping_area_name": row["shopping_area_name"] or None,
        "evidence_policy_results": policy_results,
        "evidence_interpretation": (
            "Passes strict screening thresholds, but this does not mean the estimate is precise or buy-ready."
            if strict_passes
            else "Does not pass strict screening thresholds; inspect the listed evidence reasons before fieldwork."
        ),
        "comparable_anchors": [
            {
                "name": anchor["name"],
                "weekly_passers": round(anchor["weekly_passers"]),
                "feature_distance": round(anchor["feature_distance"], 3),
                "reference_type": (
                    "co_located_training_anchor" if anchor["geo_distance_m"] < 1 else "comparable_anchor"
                ),
            }
            for anchor in row["comparable_anchors"]
        ],
        "runtime": runtime,
        "data_freshness": {
            "data_as_of": data_as_of,
            "age_days": data_age_days,
            "status": "historical_requires_current_check" if data_age_days is None or data_age_days > 365 else "recent",
            "note": "Verify construction, route, and local-condition changes since the data date.",
        },
        "field_validation_priorities": [
            "Run short pedestrian counts across relevant days and times.",
            "Record approach direction, screen orientation, sight lines, and obstructions.",
            "Observe dwell, crossing, queueing, and stopping behavior.",
            "Check recent construction and public-transport route changes.",
            "Join inventory, price/CPM, format, and audience data before purchase.",
        ],
        "boundary": (
            "Early-stage Amsterdam screening estimate; not live traffic, campaign ROI, "
            "inventory availability, price, demographics, or screen visibility."
        ),
    }


def evaluate_anchor(anchor: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    return evaluate_location(
        float(anchor["lat"]),
        float(anchor["lon"]),
        str(anchor["name"]),
        bundle=bundle,
    )


ROUTERS = ("regex", "llm")


def run(
    query: str,
    candidate_name: str = "CLI candidate",
    doc_mode: str | None = None,
    llm: LLM | None = None,
    include_review: bool = False,
    router: str | None = None,
) -> dict[str, Any]:
    """Route a request with the regular-expression router (default) or a language model."""
    mode = router or os.environ.get("ZAP_ROUTER", "regex")
    if mode not in ROUTERS:
        raise ValueError(f"Unknown router: {mode}")
    if mode == "regex":
        return run_regex(query, candidate_name, doc_mode, llm, include_review)
    bundle = load_runtime_bundle()
    try:
        chooser = llm or anthropic_llm()
        choice = choose_tool(query, [str(row["name"]) for row in bundle["anchors"]], chooser)
        result = dispatch(choice, query, bundle, candidate_name, doc_mode, chooser, include_review)
    except (DocQAError, RouterError) as error:
        result = run_regex(query, candidate_name, doc_mode, llm, include_review)
        result["router"] = {"mode": "regex_fallback", "reason": str(error)}
        return result
    result["router"] = {"mode": "llm", **choice}
    return result


def dispatch(
    choice: dict[str, Any],
    query: str,
    bundle: dict[str, Any],
    candidate_name: str,
    doc_mode: str | None,
    llm: LLM,
    include_review: bool,
) -> dict[str, Any]:
    """Run the tool the model chose. Coordinates come from the request text, never from the model."""
    tool, args = choice["tool"], choice["args"]
    brief = normalize_brief(
        {
            "objective": args.get("objective", "exposure"),
            "evidence_policy": args.get("evidence_policy", "balanced"),
            "shortlist_size": args.get("size", 5),
        }
    )
    if tool == "decline_unsupported":
        return unsupported_response(query, bundle, fields=args["fields"])
    if tool == "out_of_scope":
        return out_of_scope_response(bundle)
    if tool == "model_validation":
        return model_validation_response(bundle)
    if tool == "answer_from_docs":
        return doc_response(query, bundle, doc_mode, llm, include_review)
    if tool == "build_shortlist":
        return shortlist_response(brief, bundle)
    if tool == "rank_coordinates":
        points = extract_coordinates(query)
        if len(points) < 2:
            raise RouterError("rank_coordinates chosen but the request has fewer than two coordinates")
        return ranking_response(query, points, bundle, brief=brief)
    if tool == "evaluate_coordinate":
        lat_lon = extract_lat_lon(query)
        if not lat_lon:
            raise RouterError("evaluate_coordinate chosen but the request has no coordinate")
        candidate = evaluate_location(lat_lon[0], lat_lon[1], candidate_name, bundle=bundle)
        return {"kind": "location_evaluation", "candidate": public_candidate(candidate)}
    matches = find_anchors(args["name"], bundle["anchors"])
    if not matches:
        raise RouterError(f"No anchor matches {args['name']!r}")
    if len(matches) > 1:
        return ambiguous_response(matches, bundle)
    return {"kind": "location_evaluation", "candidate": public_candidate(evaluate_anchor(matches[0], bundle))}


def ambiguous_response(matches: list[dict[str, Any]], bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "ambiguous_reference",
        "matching_anchors": [str(row["name"]) for row in matches],
        "boundary": "The name matches more than one location; nothing was estimated. Use the full name.",
        "runtime": bundle.get("runtime", {}),
    }


def doc_response(
    query: str, bundle: dict[str, Any], doc_mode: str | None, llm: LLM | None, include_review: bool
) -> dict[str, Any]:
    mode = doc_mode or os.environ.get("ZAP_DOC_QA_MODE", "full")
    doc_result = answer_question(query, mode=mode, llm=llm)
    if doc_result["status"] == "answered":
        return doc_answer_response(doc_result, bundle)
    return out_of_scope_response(bundle, doc_result, include_review=include_review)


def shortlist_response(brief: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    candidates = [evaluate_anchor(item, bundle) for item in bundle["anchors"]]
    result = build_shortlist(candidates, brief)
    return {
        "kind": "campaign_shortlist",
        "decision_status": "screening_only",
        "boundary": "Shortlisted means priority for field validation, not a final media-buying recommendation.",
        "candidate_universe": {
            "type": "historical_training_anchors",
            "count": len(candidates),
            "is_live_zap_inventory": False,
        },
        "brief": result["brief"],
        "selected": [public_candidate(row) for row in result["selected"]],
        "field_validation_candidates": [public_candidate(row) for row in result["selected"]],
        "eligible_count": len(result["eligible"]),
        "excluded_count": len(result["excluded"]),
        "excluded": [
            {"name": item["candidate"]["name"], "reasons": item["reasons"]}
            for item in result["excluded"]
        ],
        "runtime": bundle.get("runtime", {}),
    }


def run_regex(
    query: str,
    candidate_name: str = "CLI candidate",
    doc_mode: str | None = None,
    llm: LLM | None = None,
    include_review: bool = False,
) -> dict[str, Any]:
    """Frozen regular-expression router: refusals, then deterministic tools, then documentation questions."""
    bundle = load_runtime_bundle()
    unsupported = unsupported_response(query, bundle)
    if unsupported:
        return unsupported
    points = extract_coordinates(query)
    if len(points) >= 2:
        return ranking_response(query, points, bundle)
    lat_lon = extract_lat_lon(query)
    if lat_lon:
        candidate = evaluate_location(lat_lon[0], lat_lon[1], candidate_name, bundle=bundle)
        return {"kind": "location_evaluation", "candidate": public_candidate(candidate)}

    matches = find_anchors(query, bundle["anchors"])
    anchor = matches[0] if len(matches) == 1 else None
    asks_for_shortlist = bool(re.search(SHORTLIST_PATTERN, query.lower()))
    if len(matches) > 1 and not asks_for_shortlist:
        return ambiguous_response(matches, bundle)
    if anchor and not asks_for_shortlist:
        candidate = evaluate_anchor(anchor, bundle)
        return {"kind": "location_evaluation", "candidate": public_candidate(candidate)}
    if is_model_level_question(query):
        return model_validation_response(bundle)
    if not asks_for_shortlist:
        return doc_response(query, bundle, doc_mode, llm, include_review)
    return shortlist_response(parse_campaign_brief(query), bundle)


def print_human(result: dict[str, Any]) -> None:
    if result["kind"] == "unsupported_decision":
        print(result["boundary"])
        print("Unsupported fields: " + ", ".join(result["unsupported_fields"]))
        print("Missing inputs: " + "; ".join(result["missing_inputs"]))
        for source in result.get("sources", []):
            print(f"See: {source['label']}")
        return
    if result["kind"] == "ambiguous_reference":
        print(result["boundary"])
        for name in result["matching_anchors"]:
            print(f"- {name}")
        return
    if result["kind"] == "doc_answer":
        print(result["answer"])
        print("Sources: " + "; ".join(citation["label"] for citation in result["citations"]))
        return
    if result["kind"] == "model_validation":
        print(f"Model-level validation across {result['anchor_count']} training anchors:")
        for row in result["metrics"]:
            print(f"- {row['metric'].replace('_', ' ')}: {row['value']} ({row['detail']})")
        print(result["interpretation"])
        return
    if result["kind"] == "out_of_scope":
        print(result["boundary"])
        print("Supported requests:")
        for line in result["supported_requests"]:
            print(f"- {line}")
        reason = result.get("doc_qa", {}).get("reason")
        if reason == "no_api_key":
            print("Documentation answers are off: set ANTHROPIC_API_KEY to enable them.")
        elif reason == "api_error":
            print("Documentation answers are unavailable right now (API error).")
        elif reason == "ungrounded":
            print("A draft answer was withheld because it was not fully supported by the documentation.")
        print("Documentation: " + "; ".join(result["documentation"]))
        return
    if result["kind"] == "candidate_ranking":
        brief = result["brief"]
        print(f"Ranking under the {brief['evidence_policy']} evidence policy, {brief['objective']} objective:")
        for item in result["ranked"]:
            row = item["candidate"]
            print(
                f"{item['rank']}. [tier {item['tier']}] {row['name']}: {row['predicted_weekly_passers']:,} "
                f"({row['prediction_low']:,}-{row['prediction_high']:,}); "
                f"feature combination {COVERAGE_LABELS[row['training_coverage']]}"
            )
        for item in result["excluded"]:
            print(f"Excluded {item['name']}: " + "; ".join(item["reasons"]))
        for name in result["outside_supported_area"]:
            print(f"Not evaluated, outside the supported Amsterdam area: {name}")
        if result["truncated"]:
            print(f"Only the first {result['max_candidates']} coordinates were ranked.")
        print(result["boundary"])
        return
    if result["kind"] == "location_evaluation":
        row = result["candidate"]
        print(row["name"])
        print(
            f"Predicted typical weekly passers: {row['predicted_weekly_passers']:,} "
            f"({row['prediction_low']:,}-{row['prediction_high']:,})"
        )
        print(
            "Reliability evidence: "
            f"similar-anchor error {row['similar_anchor_validation_error_pct']}%; "
            f"historical spread {row['historical_spread_pct']}%; "
            f"{row['outside_feature_count']} inputs outside range; "
            f"feature combination {COVERAGE_LABELS[row['training_coverage']]}."
        )
        print(row["boundary"])
        return

    brief = result["brief"]
    print(
        f"{brief['evidence_policy'].title()} {brief['objective']} shortlist "
        f"({result['eligible_count']} eligible):"
    )
    for index, row in enumerate(result["selected"], start=1):
        print(f"{index}. {row['name']}: {row['predicted_weekly_passers']:,} typical weekly passers")
    print(result["boundary"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Amsterdam OOH candidates with the versioned runtime bundle.")
    parser.add_argument("query", nargs="*", help="Location question or campaign shortlist request")
    parser.add_argument("--json", action="store_true", help="Return structured JSON")
    parser.add_argument("--name", default="CLI candidate", help="Label for a coordinate evaluation")
    parser.add_argument(
        "--doc-mode",
        choices=DOC_QA_MODES,
        default=None,
        help="Documentation questions: 'full' puts all docs in the prompt (default), 'rag' retrieves the top 3 sections",
    )
    parser.add_argument(
        "--router",
        choices=ROUTERS,
        default=None,
        help="'regex' (default) uses the fixed rules; 'llm' lets Claude choose the tool (needs ANTHROPIC_API_KEY)",
    )
    args = parser.parse_args()
    query = " ".join(args.query) or "Recommend a balanced top 5 exposure shortlist"
    result = run(query, candidate_name=args.name, doc_mode=args.doc_mode, router=args.router)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human(result)


if __name__ == "__main__":
    main()
