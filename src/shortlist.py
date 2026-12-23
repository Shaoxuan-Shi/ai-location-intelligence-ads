from __future__ import annotations

import re
from typing import Any


OBJECTIVE_ALIASES = {
    "general": "exposure",
    "maximum": "exposure",
    "shopping": "retail",
    "commuter": "transit",
}


def normalize_brief(brief: dict[str, Any] | None = None) -> dict[str, Any]:
    source = brief or {}
    objective = OBJECTIVE_ALIASES.get(str(source.get("objective", "exposure")), str(source.get("objective", "exposure")))
    if objective not in {"exposure", "tourism", "retail", "transit"}:
        objective = "exposure"
    evidence_policy = str(source.get("evidence_policy", source.get("evidencePolicy", "balanced")))
    if evidence_policy not in {"strict", "balanced", "exploratory"}:
        evidence_policy = "balanced"
    shortlist_size = max(1, min(8, int(source.get("shortlist_size", source.get("shortlistSize", 3)) or 3)))
    return {"objective": objective, "evidence_policy": evidence_policy, "shortlist_size": shortlist_size}


def parse_campaign_brief(query: str) -> dict[str, Any]:
    q = query.lower()
    objective = "exposure"
    if re.search(r"touris|visitor|museum|hotel", q):
        objective = "tourism"
    elif re.search(r"retail|shopping|shop|store|fashion", q):
        objective = "retail"
    elif re.search(r"transit|commut|station|metro|tram", q):
        objective = "transit"
    evidence_policy = "balanced"
    if "strict" in q:
        evidence_policy = "strict"
    elif re.search(r"explor|relax", q):
        evidence_policy = "exploratory"
    return normalize_brief(
        {
            "objective": objective,
            "evidence_policy": evidence_policy,
            "shortlist_size": parse_shortlist_size(q) or 5,
        }
    )


NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}


def parse_shortlist_size(q: str) -> int | None:
    """Mirror the dashboard parser: 'top 3', 'shortlist of three', '3 sites', 'three-site'."""
    numeric = re.search(r"(?:top|shortlist(?: of)?|select|choose|build(?: a)?)\s+(?:a\s+)?([1-8])(?:\s|-|$)", q) or re.search(
        r"\b([1-8])(?:-site| site)", q
    )
    if numeric:
        return int(numeric.group(1))
    for word, value in NUMBER_WORDS.items():
        if re.search(rf"(?:top|shortlist(?: of)?|select|choose)\s+{word}\b|\b{word}[ -]sites?\b", q):
            return value
    return None


def _number(row: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in row and row[key] not in {None, ""}:
            return float(row[key])
    return default


def objective_reasons(row: dict[str, Any], brief: dict[str, Any]) -> list[str]:
    objective = brief["objective"]
    fields = {
        "tourism": ("tourism_percentile", "tourismPct"),
        "retail": ("retail_percentile", "retailPct"),
        "transit": ("transit_percentile", "transitPct"),
    }
    if objective == "exposure":
        return []
    value = _number(row, *fields[objective])
    return [] if value >= 60 else [f"{objective} context is percentile {round(value)}, below 60"]


COVERAGE_LABELS = {
    "within": "within training coverage",
    "edge": "at the edge of training coverage",
    "outside": "outside training coverage",
}


def training_coverage(joint_similarity_percentile: float) -> str:
    """Plain-language tier for how familiar a candidate's feature combination is.

    The percentile compares the candidate's distance to its nearest training anchor
    in feature space with the training anchors' own nearest-neighbour distances.
    The cut-offs are the evidence-policy thresholds: strict needs 25, balanced 10.
    """
    if joint_similarity_percentile >= 25:
        return "within"
    if joint_similarity_percentile >= 10:
        return "edge"
    return "outside"


def evidence_reasons(row: dict[str, Any], brief: dict[str, Any]) -> list[str]:
    policy = brief["evidence_policy"]
    if policy == "exploratory":
        return []
    outside = _number(row, "outside_feature_count", "outsideFeatureCount")
    error = _number(row, "similar_anchor_validation_error", "comparableError")
    variability = _number(row, "comparable_anchor_variability", "variability")
    similarity = _number(row, "joint_feature_similarity_percentile", "jointSimilarityPct")
    support = _number(row, "feature_support_count", "supportCount")
    reasons = []
    if policy == "strict":
        if outside > 0:
            reasons.append(f"{round(outside)} inputs outside training range")
        if error > 0.75:
            reasons.append(f"{round(error * 100)}% similar-anchor held-out error exceeds 75%")
        if variability > 0.45:
            reasons.append(f"{round(variability * 100)}% historical spread exceeds 45%")
        if similarity < 25:
            reasons.append(f"feature combination is {COVERAGE_LABELS[training_coverage(similarity)]}")
        if support == 0:
            reasons.append("no anchor falls within the typical feature-match threshold")
    else:
        if outside > 1:
            reasons.append(f"{round(outside)} inputs outside training range")
        if error > 1.5:
            reasons.append(f"{round(error * 100)}% similar-anchor held-out error exceeds 150%")
        if similarity < 10:
            reasons.append("feature combination is outside training coverage")
    return reasons


def build_shortlist(candidates: list[dict[str, Any]], brief: dict[str, Any] | None = None) -> dict[str, Any]:
    normalized = normalize_brief(brief)
    eligible = []
    excluded = []
    for candidate in candidates:
        reasons = objective_reasons(candidate, normalized) + evidence_reasons(candidate, normalized)
        if reasons:
            excluded.append({"candidate": candidate, "reasons": reasons})
        else:
            eligible.append(candidate)
    ranked = sorted(
        eligible,
        key=lambda row: _number(row, "predicted_weekly_passers", "predicted"),
        reverse=True,
    )
    return {
        "brief": normalized,
        "eligible": eligible,
        "excluded": excluded,
        "ranked": ranked,
        "selected": ranked[: normalized["shortlist_size"]],
    }


MAX_RANKED_CANDIDATES = 12


def rank_with_tiers(candidates: list[dict[str, Any]], brief: dict[str, Any] | None = None) -> dict[str, Any]:
    """Filter by the brief, order eligible candidates by predicted passers, and group close calls.

    A new tier starts only when the higher candidate's estimate lies above the next
    candidate's prediction interval. Candidates in one tier cannot be told apart.
    """
    result = build_shortlist(candidates, brief)
    ranked = []
    tier = 0
    previous = None
    for index, row in enumerate(result["ranked"], start=1):
        if previous is None or _number(previous, "predicted_weekly_passers", "predicted") > _number(
            row, "prediction_high", "high"
        ):
            tier += 1
        ranked.append({"rank": index, "tier": tier, "candidate": row})
        previous = row
    return {"brief": result["brief"], "ranked": ranked, "excluded": result["excluded"]}
