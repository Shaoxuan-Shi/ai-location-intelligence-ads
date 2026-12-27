from __future__ import annotations

import json
import math
from typing import Any

from build_features import load_horeca_points, load_osm_points
from utils import (
    APP_DIR,
    DATA_RAW,
    OUTPUT_TABLES,
    html_safe_json,
    quantile,
    read_csv,
    read_json,
    safe_float,
    write_compact_json,
)


def compact_anchor(row: dict[str, str]) -> dict[str, object]:
    return {
        "name": row["location_name"],
        "lat": round(safe_float(row["lat"]), 6),
        "lon": round(safe_float(row["lon"]), 6),
        "actual": round(safe_float(row["weekly_passers"])),
        "mean": round(safe_float(row.get("mean_weekly_passers"))),
        "p25": round(safe_float(row.get("p25_weekly_passers"))),
        "p75": round(safe_float(row.get("p75_weekly_passers"))),
        "variability": safe_float(row.get("variability_ratio")),
        "predicted": round(safe_float(row["predicted_weekly_passers"])),
        "looPredicted": round(safe_float(row.get("loocv_predicted_weekly_passers"))),
        "low": round(safe_float(row["prediction_low"])),
        "high": round(safe_float(row["prediction_high"])),
        "rank": int(safe_float(row["predicted_rank"])),
        "shoppingArea": row["shopping_area_name"],
        "retailPct": safe_float(row["shop_count_80m_percentile"]),
        "horecaPct": safe_float(row["horeca_count_120m_percentile"]),
        "transitPct": safe_float(row["transit_stop_count_250m_percentile"]),
        "tourismPct": safe_float(row["tourism_poi_count_300m_percentile"]),
        "nearbyAnchorPct": safe_float(row.get("nearby_anchor_median_passers_percentile")),
        "retail": round(safe_float(row["shop_count_80m"])),
        "horeca": round(safe_float(row["horeca_count_120m"])),
        "transit": round(safe_float(row["transit_stop_count_250m"])),
        "nearestTransit": safe_float(row["distance_to_nearest_transit_m"]),
        "tourism": round(safe_float(row["tourism_poi_count_300m"])),
        "nearbyAnchorExposure": round(safe_float(row.get("nearby_anchor_median_passers"))),
        "nearestAnchorDistance": safe_float(row.get("nearest_anchor_distance_m")),
        "nearestAnchorName": row.get("nearest_anchor_name", ""),
        "looPctError": safe_float(row.get("loocv_absolute_percentage_error")) / 100,
        "intervalWidthRatio": safe_float(row.get("interval_width_ratio")),
        "featureMaxAbsZ": safe_float(row.get("feature_max_abs_z")),
        "rawFeatures": {
            "shop_count_80m": safe_float(row["shop_count_80m"]),
            "horeca_count_120m": safe_float(row["horeca_count_120m"]),
            "transit_stop_count_250m": safe_float(row["transit_stop_count_250m"]),
            "distance_to_nearest_transit_m": safe_float(row["distance_to_nearest_transit_m"]),
            "tourism_poi_count_300m": safe_float(row["tourism_poi_count_300m"]),
            "in_official_shopping_area": safe_float(row["in_official_shopping_area"]),
            "high_street_shop_count_120m": safe_float(row.get("high_street_shop_count_120m")),
            "in_key_shopping_area": safe_float(row.get("in_key_shopping_area")),
            "lodging_count_500m": safe_float(row.get("lodging_count_500m")),
            "horeca_count_200m": safe_float(row.get("horeca_count_200m")),
            "nearby_anchor_median_passers": safe_float(row.get("nearby_anchor_median_passers")),
        },
    }


def compact_pois() -> list[list[object]]:
    rows: list[list[object]] = []
    for point in load_osm_points():
        subtype = point.get("shop_type") or point.get("tourism_type") or point.get("transit_type") or ""
        rows.append([round(float(point["lat"]), 6), round(float(point["lon"]), 6), point["category"], subtype])
    for point in load_horeca_points():
        rows.append([round(float(point["lat"]), 6), round(float(point["lon"]), 6), "horeca", point.get("category", "")])
    return rows


def compact_shopping_areas() -> list[dict[str, Any]]:
    data = read_json(DATA_RAW / "winkelgebieden.geojson")
    areas = []
    for feature in data.get("features", []):
        props = feature.get("properties", {})
        areas.append(
            {
                "name": props.get("gebiedsnaam") or "",
                "category": props.get("categorie") or "",
                "geometry": feature.get("geometry"),
            }
        )
    return areas


def training_values(anchors: list[dict[str, object]]) -> dict[str, list[float]]:
    mapping = {
        "shop_count_80m": "retail",
        "shop_count_120m": "shop_count_120m",
        "horeca_count_120m": "horeca",
        "transit_stop_count_250m": "transit",
        "distance_to_nearest_transit_m": "nearestTransit",
        "tourism_poi_count_300m": "tourism",
        "nearby_anchor_median_passers": "nearbyAnchorExposure",
    }
    feature_rows = read_csv(OUTPUT_TABLES.parent.parent / "data" / "processed" / "site_features_weekly.csv")
    values: dict[str, list[float]] = {}
    for raw_name in mapping:
        if raw_name == "nearby_anchor_median_passers":
            values[raw_name] = [safe_float(anchor["nearbyAnchorExposure"]) for anchor in anchors]
        else:
            values[raw_name] = [safe_float(row[raw_name]) for row in feature_rows]
    return values


def model_feature_ranges(feature_rows: list[dict[str, str]], artifact: dict[str, Any]) -> dict[str, dict[str, float]]:
    ranges = {}
    for spec in artifact["features"]:
        values = [safe_float(row.get(spec["name"])) for row in feature_rows]
        ranges[spec["name"]] = {"min": min(values), "max": max(values)}
    return ranges


def numeric_range(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    median = ordered[midpoint] if len(ordered) % 2 else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    return {"min": min(ordered), "median": median, "max": max(ordered)}


def feature_support_summary(anchors: list[dict[str, object]], artifact: dict[str, Any]) -> dict[str, Any]:
    vectors = []
    for anchor in anchors:
        values = []
        raw_features = anchor["rawFeatures"]
        for spec in artifact["features"]:
            value = safe_float(raw_features.get(spec["name"]))
            transformed = value if spec.get("transform") == "identity" else math.log1p(max(value, 0.0))
            values.append((transformed - safe_float(spec["mean"])) / (safe_float(spec["std"], 1.0) or 1.0))
        vectors.append(values)

    nearest_distances = []
    for index, vector in enumerate(vectors):
        distances = [
            (sum((left - right) ** 2 for left, right in zip(vector, other)) / len(vector)) ** 0.5
            for other_index, other in enumerate(vectors)
            if other_index != index
        ]
        nearest_distances.append(min(distances))
    return {
        "nearestDistances": nearest_distances,
        "typicalThreshold": quantile(nearest_distances, 0.75),
    }


ASSISTANT_CONFIG = APP_DIR.parent / "worker" / "public_config.json"


def assistant_config() -> dict[str, str]:
    """Public settings for the chat box. Empty values keep the rule-based planner only."""
    if not ASSISTANT_CONFIG.is_file():
        return {"worker_url": "", "turnstile_site_key": ""}
    config = read_json(ASSISTANT_CONFIG)
    return {key: str(config.get(key, "")) for key in ["worker_url", "turnstile_site_key"]}


def main() -> None:
    runtime_path = OUTPUT_TABLES.parent / "runtime" / "runtime_bundle.json"
    try:
        pois = compact_pois()
        shopping_areas = compact_shopping_areas()
    except FileNotFoundError:
        if not runtime_path.is_file():
            raise
        context = read_json(runtime_path)
    else:
        anchors = [compact_anchor(row) for row in read_csv(OUTPUT_TABLES / "site_predictions_weekly.csv")]
        anchors.sort(key=lambda row: row["rank"])
        artifact = read_json(OUTPUT_TABLES / "model_artifact.json")
        metrics = read_csv(OUTPUT_TABLES / "model_metrics.csv")
        validation_summary = read_csv(OUTPUT_TABLES / "model_validation_summary.csv")
        residuals = read_csv(OUTPUT_TABLES / "largest_residuals.csv")
        feature_rows = read_csv(OUTPUT_TABLES.parent.parent / "data" / "processed" / "site_features_weekly.csv")
        audit = read_csv(OUTPUT_TABLES.parent.parent / "data" / "processed" / "crowdmonitor_weekly_audit.csv")
        audit_values = {row["metric"]: row["value"] for row in audit}
        data_as_of = str(audit_values.get("last_week", "unknown"))[:10]
        model_version = f"{artifact.get('model', 'footfall-model')}-{data_as_of}-v1"
        context = {
            "anchors": anchors,
            "pois": pois,
            "shoppingAreas": shopping_areas,
            "model": {
                "coefficients": artifact["coefficients"],
                "features": artifact["features"],
                "rmseLogFit": artifact["rmse_log_fit"],
                "intervalLogMargin": artifact.get("interval_log_margin", artifact["rmse_log_fit"]),
                "intervalMethod": artifact.get("interval_method", "log residual margin"),
            },
            "modelFeatureRanges": model_feature_ranges(feature_rows, artifact),
            "evidenceRanges": {
                "looError": numeric_range([safe_float(anchor["looPctError"]) for anchor in anchors]),
                "variability": numeric_range([safe_float(anchor["variability"]) for anchor in anchors]),
            },
            "featureSupport": feature_support_summary(anchors, artifact),
            "trainingValues": training_values(anchors),
            "metrics": metrics[:6],
            "validationSummary": validation_summary,
            "residuals": residuals,
            "audit": audit_values,
            "runtime": {
                "schema_version": "1.0.0",
                "model_version": model_version,
                "data_as_of": data_as_of,
                "geography": "Amsterdam",
                "target": "typical weekly pedestrian exposure",
            },
        }
        write_compact_json(runtime_path, context)
    html_template = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Amsterdam AI Location Intelligence</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha384-sHL9NAb7lN7rfvG5lfHpm643Xkcjzp4jFvuavGOndn6pjVqS6ny56CAt3nsEVT4H" crossorigin="anonymous">
  <link rel="stylesheet" href="https://unpkg.com/maplibre-gl@5.6.1/dist/maplibre-gl.css" integrity="sha384-Nq6PQ+9vJPvw7U/VfDELyrWoGQMsy0gi6QShhaSrGzkpF5KkM40csg2leky+YMTd" crossorigin="anonymous">
  <style>
    :root {
      --bg: #f2f6f4;
      --panel: #ffffff;
      --ink: #152321;
      --muted: #65736f;
      --line: #d8e1dd;
      --accent: #0b7d70;
      --accent-dark: #08645a;
      --warning: #a86110;
      --risk: #ae493c;
      --soft: #e7f3ef;
      --warning-soft: #fff2d6;
      --risk-soft: #fbe8e5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }
    h1, h2, h3, p { margin-top: 0; }
    h1, h2, h3 { font-weight: 600; }
    h1 { margin-bottom: 5px; font-size: clamp(24px, 2vw, 32px); letter-spacing: -0.025em; }
    h2 { margin-bottom: 6px; font-size: 19px; }
    h3 { margin-bottom: 7px; font-size: 15px; }
    button, input, select, textarea { font: inherit; }
    button { cursor: pointer; }
    .app-header {
      min-height: 70px;
      display: grid;
      grid-template-columns: minmax(270px, 1fr) auto minmax(270px, 1fr);
      align-items: center;
      gap: 20px;
      padding: 0 24px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    .brand { display: flex; align-items: center; gap: 11px; }
    .brand-mark {
      width: 36px;
      height: 36px;
      display: grid;
      place-items: center;
      border-radius: 10px;
      color: #fff;
      background: var(--accent);
      font-weight: 700;
    }
    .brand strong { display: block; font-size: 15px; }
    .brand span { display: block; margin-top: 2px; color: var(--muted); font-size: 12px; }
    .workspace-tabs { display: flex; align-self: stretch; gap: 28px; }
    .workspace-tab {
      width: auto;
      border: 0;
      border-bottom: 3px solid transparent;
      padding: 0 3px;
      color: var(--muted);
      background: transparent;
      font-weight: 600;
    }
    .workspace-tab[aria-selected="true"] { color: var(--ink); border-bottom-color: var(--accent); }
    .header-meta { justify-self: end; color: var(--muted); font-size: 12px; text-align: right; }
    .workspace { display: none; }
    .workspace.active { display: block; }
    .subtitle { margin-bottom: 0; color: var(--muted); font-size: 14px; }
    .eyebrow { margin-bottom: 7px; color: var(--accent); font-size: 11px; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }
    label { display: grid; gap: 5px; color: var(--muted); font-size: 12px; }
    input, textarea, select {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 9px 10px;
      color: var(--ink);
      background: var(--panel);
    }
    textarea { min-height: 78px; resize: vertical; }
    .primary-button, .secondary-button, .text-button, .icon-button, .suggestion {
      border: 1px solid var(--accent);
      border-radius: 8px;
      padding: 9px 12px;
      color: #fff;
      background: var(--accent);
      font-weight: 600;
    }
    .primary-button:hover { background: var(--accent-dark); }
    .secondary-button { border-color: var(--line); color: var(--ink); background: var(--panel); }
    .text-button { width: auto; border: 0; padding: 3px 0; color: var(--accent); background: transparent; }
    .icon-button { width: 36px; min-width: 36px; padding: 7px; border-color: var(--line); color: var(--risk); background: var(--panel); font-size: 18px; line-height: 1; }
    .button-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .note { margin: 7px 0 0; color: var(--muted); font-size: 12px; line-height: 1.45; }
    .map-load-error {
      position: absolute;
      z-index: 1000;
      top: 12px;
      left: 50%;
      transform: translateX(-50%);
      max-width: min(520px, calc(100% - 48px));
      padding: 9px 12px;
      border: 1px solid var(--warning);
      border-radius: 8px;
      color: var(--ink);
      background: rgba(255, 255, 255, .96);
      font-size: 12px;
      box-shadow: 0 8px 24px rgba(21, 35, 33, .12);
    }

    /* Explore workspace */
    .explore-layout { display: grid; grid-template-columns: minmax(0, 1.08fr) minmax(430px, .92fr); min-height: calc(100vh - 70px); }
    .explore-map { position: relative; min-height: 690px; border-right: 1px solid var(--line); }
    #map { width: 100%; height: 100%; min-height: 690px; }
    .explore-panel { padding: clamp(22px, 3vw, 44px); background: var(--panel); overflow: auto; }
    .explore-panel-inner { width: min(600px, 100%); margin: 0 auto; }
    .location-inputs { display: grid; grid-template-columns: 1.25fr 1fr 1fr; gap: 8px; margin: 22px 0 9px; }
    .result-card { margin-top: 24px; }
    .result-header { display: flex; justify-content: space-between; align-items: start; gap: 12px; }
    .result-header h2 { font-size: 24px; }
    .estimate-block { margin: 22px 0 16px; }
    .estimate-block strong { display: block; font-size: clamp(38px, 4vw, 52px); font-weight: 650; letter-spacing: -0.04em; }
    .estimate-block span { color: var(--muted); font-size: 13px; }
    .result-actions { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-top: 18px; }
    .result-actions button { width: 100%; }
    details.evidence-details { margin-top: 18px; border-top: 1px solid var(--line); padding-top: 14px; }
    details.evidence-details summary { cursor: pointer; color: var(--accent); font-weight: 600; }
    .metrics, .evidence-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 14px 0; }
    .metric, .evidence { border-top: 1px solid var(--line); padding-top: 9px; }
    .metric span, .evidence span { display: block; color: var(--muted); font-size: 11px; line-height: 1.4; }
    .metric strong, .evidence strong { display: block; margin: 3px 0; font-size: 16px; font-weight: 600; }
    .bars { display: grid; gap: 8px; margin-top: 13px; }
    .bar-row { display: grid; grid-template-columns: 74px 1fr 34px; align-items: center; gap: 8px; font-size: 12px; }
    .bar { height: 7px; border-radius: 999px; overflow: hidden; background: #dfe9e5; }
    .bar span { display: block; height: 100%; background: var(--accent); }
    .pill, .reliability-badge, .status-label {
      display: inline-flex;
      width: fit-content;
      align-items: center;
      border-radius: 999px;
      padding: 5px 9px;
      color: var(--accent-dark);
      background: var(--soft);
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
    }
    .reliability-badge.moderate, .status-eligible { color: var(--warning); background: var(--warning-soft); }
    .reliability-badge.weak, .status-excluded { color: var(--risk); background: var(--risk-soft); }
    .explore-message { min-height: 18px; margin-top: 9px; color: var(--accent); font-size: 12px; }

    /* Shortlist workspace */
    .shortlist-workspace { padding: 26px clamp(18px, 3vw, 42px) 30px; }
    .shortlist-heading { display: flex; justify-content: space-between; align-items: end; gap: 18px; margin-bottom: 20px; }
    .builder-actions { display: flex; align-items: center; gap: 8px; }
    .builder-actions button { width: auto; }
    .campaign-summary { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
    .summary-card { min-height: 92px; padding: 17px 20px; border: 1px solid var(--line); border-radius: 12px; background: var(--panel); }
    .summary-card span { display: block; color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
    .summary-card strong { display: block; margin-top: 8px; font-size: 21px; font-weight: 650; }
    .summary-card.emphasis strong { color: var(--accent); }
    .shortlist-layout { display: grid; grid-template-columns: minmax(0, 1fr) minmax(320px, 380px); gap: 18px; align-items: start; }
    .comparison-panel, .selected-panel { border: 1px solid var(--line); border-radius: 13px; background: var(--panel); overflow: hidden; }
    .comparison-toolbar { display: grid; grid-template-columns: 1.25fr 1fr 110px; gap: 8px; padding: 14px 16px; border-bottom: 1px solid var(--line); }
    .candidate-table { width: 100%; table-layout: fixed; border-collapse: collapse; }
    .candidate-table th { padding: 12px 13px; color: var(--muted); background: #f7faf8; font-size: 10px; font-weight: 700; letter-spacing: .08em; text-align: left; text-transform: uppercase; }
    .candidate-table td { padding: 16px 13px; border-top: 1px solid var(--line); vertical-align: middle; }
    .candidate-table .candidate-row { cursor: pointer; }
    .candidate-table .candidate-row:hover, .candidate-table .candidate-row.selected { background: #f0f8f5; }
    .candidate-table .candidate-row.selected td:first-child { box-shadow: inset 4px 0 0 var(--accent); }
    .candidate-name { display: block; font-weight: 700; line-height: 1.25; }
    .candidate-context { display: block; margin-top: 4px; color: var(--muted); font-size: 11px; }
    .weekly-estimate { display: block; font-size: 18px; font-weight: 700; }
    .weekly-unit { display: block; margin-top: 3px; color: var(--muted); font-size: 10px; }
    .interval-visual { min-width: 110px; }
    .interval-track { position: relative; height: 5px; margin: 4px 0 6px; border-radius: 99px; background: #dfe8e4; }
    .interval-track span { position: absolute; top: -3px; left: 17%; width: 66%; height: 11px; border-left: 2px solid var(--accent); border-right: 2px solid var(--accent); }
    .interval-track span::after { content: ''; position: absolute; top: 4px; left: 0; right: 0; height: 3px; background: #63aa9e; }
    .interval-labels { display: flex; justify-content: space-between; color: var(--muted); font-size: 10px; }
    .status-shortlisted { color: var(--accent-dark); background: var(--soft); }
    .candidate-status-stack { display: flex; flex-wrap: wrap; gap: 5px; }
    .candidate-rank { color: var(--muted); font-weight: 700; }
    .row-actions { display: flex; align-items: center; justify-content: flex-end; gap: 5px; }
    .row-actions .text-button { color: var(--risk); font-size: 18px; }
    .evidence-trigger { width: 30px; border: 0; padding: 4px; color: var(--muted); background: transparent; font-size: 18px; }
    .evidence-detail-row td { padding: 0; background: #f8fbfa; }
    .evidence-detail-row[hidden] { display: none; }
    .evidence-detail { padding: 16px 22px 18px 74px; color: var(--muted); font-size: 12px; line-height: 1.5; }
    .evidence-detail strong { color: var(--ink); }
    .evidence-detail div + div { margin-top: 5px; }
    .comparison-empty { padding: 34px 20px; text-align: center; color: var(--muted); }
    .demo-action { margin-top: 10px; }
    .demo-action[hidden] { display: none; }
    .comparison-footer { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 12px 16px; border-top: 1px solid var(--line); }
    .selected-panel { position: sticky; top: 16px; }
    .selected-panel-heading { display: flex; justify-content: space-between; align-items: center; padding: 16px 18px; }
    .selected-panel-heading h2 { margin: 0; }
    #shortlistMap { width: calc(100% - 32px); height: 245px; margin: 0 16px; border: 1px solid var(--line); border-radius: 11px; background: #eaf0ed; }
    .selected-detail { padding: 18px; }
    .selected-detail h2 { margin-bottom: 4px; font-size: 22px; }
    .detail-coordinates { margin-bottom: 15px; color: var(--muted); font-size: 12px; }
    .detail-estimate { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; padding-top: 15px; border-top: 1px solid var(--line); }
    .detail-estimate strong { font-size: 34px; letter-spacing: -0.03em; }
    .detail-estimate span { color: var(--muted); font-size: 11px; }
    .detail-interval { margin: 2px 0 14px; color: var(--muted); font-size: 12px; }
    .reliability-callout { display: flex; justify-content: space-between; gap: 10px; padding: 12px 14px; border-radius: 9px; color: var(--warning); background: var(--warning-soft); font-size: 12px; font-weight: 700; }
    .contextual-agent { margin-top: 16px; padding: 15px; border: 1px solid #b9d9d2; border-radius: 11px; background: #f2f9f7; }
    .contextual-agent h3 { margin-bottom: 5px; }
    .assistant-scope { margin-bottom: 10px; color: var(--muted); font-size: 12px; line-height: 1.45; }
    .suggestions { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
    .suggestion { width: auto; padding: 6px 8px; border-color: #b9d9d2; color: var(--accent-dark); background: var(--panel); font-size: 11px; text-align: left; }
    .agent-input-row { display: grid; grid-template-columns: 1fr auto; gap: 7px; }
    .agent-input-row textarea { min-height: 70px; }
    .agent-input-row button { width: 76px; }
    .answer { white-space: pre-wrap; margin-top: 9px; padding: 10px; border-radius: 8px; color: var(--ink); background: var(--panel); font-size: 12px; line-height: 1.5; }
    .answer:empty { display: none; }
    .screening-boundary { display: flex; gap: 12px; margin-top: 18px; padding: 15px 18px; border: 1px solid var(--line); border-radius: 12px; color: var(--muted); background: var(--panel); font-size: 12px; line-height: 1.5; }
    .screening-boundary strong { color: var(--ink); }

    /* Methodology workspace */
    .methodology-workspace { padding: 28px clamp(18px, 4vw, 58px) 40px; }
    .methodology-intro { margin-bottom: 22px; }
    .methodology-grid { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(360px, .85fr); gap: 18px; align-items: start; }
    .method-card { padding: 20px; border: 1px solid var(--line); border-radius: 12px; background: var(--panel); }
    .anchor-table { max-height: 590px; overflow: auto; }
    .method-card table { width: 100%; border-collapse: collapse; font-size: 12px; }
    .method-card th, .method-card td { padding: 9px 7px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
    .method-card th { color: var(--muted); font-weight: 600; }
    .method-card tr { cursor: pointer; }
    .method-card tr:hover { background: var(--soft); }

    @media (max-width: 1120px) {
      .app-header { grid-template-columns: 1fr auto; }
      .workspace-tabs { grid-column: 1 / -1; grid-row: 2; height: 46px; justify-self: start; }
      .header-meta { display: none; }
      .explore-layout { grid-template-columns: 1fr; }
      .explore-map, #map { min-height: 470px; }
      .shortlist-layout { grid-template-columns: 1fr; }
      .selected-panel { position: static; display: grid; grid-template-columns: 360px 1fr; }
      .selected-panel-heading { grid-column: 1 / -1; }
      #shortlistMap { width: calc(100% - 16px); margin: 0 0 16px 16px; }
      .campaign-summary { grid-template-columns: 1fr 1fr; }
    }
    @media (max-width: 760px) {
      .app-header { padding: 10px 14px 0; }
      .brand span { display: none; }
      .workspace-tabs { gap: 18px; overflow-x: auto; }
      .explore-panel { padding: 22px 16px; }
      .location-inputs { grid-template-columns: 1fr; }
      .shortlist-workspace, .methodology-workspace { padding: 20px 12px 28px; }
      .shortlist-heading { display: block; }
      .builder-actions { margin-top: 14px; }
      .campaign-summary { grid-template-columns: 1fr 1fr; }
      .comparison-toolbar { grid-template-columns: 1fr 1fr; }
      .comparison-toolbar label:last-child { grid-column: 1 / -1; }
      .candidate-table th:nth-child(4), .candidate-table td:nth-child(4) { display: none; }
      .candidate-table th, .candidate-table td { padding: 12px 8px; }
      .selected-panel { display: block; }
      #shortlistMap { width: calc(100% - 32px); margin: 0 16px; }
      .methodology-grid { grid-template-columns: 1fr; }
      .metrics, .evidence-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 520px) {
      h1 { font-size: 24px; }
      .campaign-summary { grid-template-columns: 1fr; }
      .summary-card { min-height: 78px; }
      .comparison-toolbar { grid-template-columns: 1fr; }
      .comparison-toolbar label:last-child { grid-column: auto; }
      .candidate-table th:nth-child(3), .candidate-table td:nth-child(3) { display: none; }
      .candidate-name { font-size: 12px; }
      .weekly-estimate { font-size: 15px; }
      .evidence-detail { padding-left: 18px; }
      .result-actions, .button-row, .agent-input-row { grid-template-columns: 1fr; }
      .agent-input-row button { width: 100%; }
    }
  </style>
</head>
<body>
  <header class="app-header">
    <div class="brand">
      <div class="brand-mark">Z</div>
      <div><strong>Amsterdam Location Intelligence</strong><span>OOH screening workspace</span></div>
    </div>
    <nav class="workspace-tabs" aria-label="Dashboard workspaces">
      <button class="workspace-tab" type="button" data-workspace="explore" aria-selected="true">Explore</button>
      <button class="workspace-tab" type="button" data-workspace="shortlist" aria-selected="false">Shortlist</button>
      <button class="workspace-tab" type="button" data-workspace="methodology" aria-selected="false">Methodology</button>
    </nav>
    <div class="header-meta">Screening support<br>not media-buying approval</div>
  </header>

  <main>
    <section id="workspace-explore" class="workspace active" data-workspace-panel="explore">
      <div class="explore-layout">
        <div class="explore-map"><div id="map" aria-label="Map of training anchors and custom candidate"></div></div>
        <div class="explore-panel">
          <div class="explore-panel-inner">
            <p class="eyebrow">Explore</p>
            <h1>Evaluate a candidate location</h1>
            <p class="subtitle">Choose a point in Amsterdam, review the exposure estimate, then decide whether it belongs in the campaign workspace.</p>
            <div class="location-inputs">
              <label>Name<input id="candidateName" value="Custom candidate"></label>
              <label>Latitude<input id="latInput" value="52.370216"></label>
              <label>Longitude<input id="lonInput" value="4.895168"></label>
            </div>
            <div class="button-row">
              <button class="primary-button" id="evaluateBtn">Evaluate location</button>
              <button class="secondary-button" id="sampleBtn">Use Kalverstraat</button>
            </div>
            <p class="note">Clicking the map fills the coordinates. Supported area: latitude 52.30–52.43 and longitude 4.75–5.05.</p>
            <div id="candidateResult" class="result-card"></div>
            <div class="result-actions">
              <button class="primary-button" id="saveCandidateBtn">Add to shortlist</button>
              <button class="secondary-button" id="openShortlistBtn">Open shortlist</button>
            </div>
            <div id="exploreMessage" class="explore-message" aria-live="polite"></div>
          </div>
        </div>
      </div>
    </section>

    <section id="workspace-shortlist" class="workspace shortlist-workspace" data-workspace-panel="shortlist">
      <div class="shortlist-heading">
        <div><p class="eyebrow">Decision workspace</p><h1>Campaign shortlist</h1><p class="subtitle">Compare candidate exposure, uncertainty, and evidence without leaving the decision view.</p></div>
        <div class="builder-actions">
          <button class="secondary-button" id="sampleCandidatesBtn">Load demo candidates</button>
          <button class="icon-button" id="clearCandidatesBtn" title="Clear all candidate locations" aria-label="Clear all candidate locations">&times;</button>
        </div>
      </div>

      <div class="campaign-summary" aria-label="Campaign summary">
        <div class="summary-card"><span>Objective</span><strong id="summaryObjective">Maximum exposure</strong></div>
        <div class="summary-card"><span>Evidence policy</span><strong id="summaryPolicy">Balanced</strong></div>
        <div class="summary-card emphasis"><span>Selected</span><strong id="summarySelected">0 locations</strong></div>
        <div class="summary-card"><span>Decision stage</span><strong>Field validation</strong></div>
      </div>

      <div class="shortlist-layout">
        <div class="comparison-panel">
          <div class="comparison-toolbar">
            <label>Primary objective<select id="campaignObjective">
              <option value="exposure">Maximum weekly exposure</option>
              <option value="tourism">Tourism awareness</option>
              <option value="retail">Retail / high-street</option>
              <option value="transit">Transit / commuter</option>
            </select></label>
            <label>Evidence policy<select id="evidencePolicy">
              <option value="balanced">Balanced</option>
              <option value="strict">Strict</option>
              <option value="exploratory">Exploratory</option>
            </select></label>
            <label>Shortlist size<input id="shortlistSize" type="number" min="1" max="8" value="3"></label>
          </div>
          <table class="candidate-table">
            <colgroup><col style="width:7%"><col style="width:27%"><col style="width:16%"><col style="width:23%"><col style="width:18%"><col style="width:9%"></colgroup>
            <thead><tr><th>#</th><th>Candidate</th><th>Weekly estimate</th><th>Approx. 80% interval</th><th>Reliability / status</th><th></th></tr></thead>
            <tbody id="savedCandidates"></tbody>
          </table>
          <div id="comparisonEmpty" class="comparison-empty">
            <strong>No candidates yet.</strong><br>Evaluate a location in Explore or load demo candidates to compare the workflow.
            <div id="demoAction" class="demo-action"><button class="text-button" id="emptySampleCandidatesBtn">Try with demo locations</button></div>
          </div>
          <div class="comparison-footer"><p class="note" id="candidateWorkspaceNote"></p><button class="text-button" id="addAnotherCandidateBtn">+ Add candidate</button></div>
        </div>

        <aside class="selected-panel" aria-label="Selected candidate details">
          <div class="selected-panel-heading"><h2>Selected location</h2><span class="pill" id="detailRank">No selection</span></div>
          <div id="shortlistMap" aria-label="Map of selected shortlist location"></div>
          <div class="selected-detail">
            <p class="eyebrow" id="detailStatus">Add a candidate</p>
            <h2 id="detailName">Nothing selected</h2>
            <p class="detail-coordinates" id="detailCoordinates">Choose a row to inspect its evidence.</p>
            <div class="detail-estimate"><strong id="detailEstimate">—</strong><span>estimated weekly passers</span></div>
            <p class="detail-interval" id="detailInterval">Approx. 80% interval —</p>
            <div class="reliability-callout"><span id="detailReliability">Reliability: —</span><span id="detailCaution">Evidence pending</span></div>
            <div class="contextual-agent">
              <h3>Contextual analyst</h3>
              <p class="assistant-scope">Ask about this candidate or compare it with the current shortlist. Answers stay within available evidence.</p>
              <div id="suggestions" class="suggestions" aria-label="Suggested questions"></div>
              <div class="agent-input-row"><textarea id="askInput" placeholder="Why is uncertainty wide?"></textarea><button class="primary-button" id="askBtn">Ask</button></div>
              <div id="answer" class="answer" aria-live="polite"></div>
              <div id="turnstileBox"></div>
              <p class="assistant-scope" id="assistantNote" hidden>Questions are sent to Anthropic's Claude, which picks the tool or answers from the project documentation; every number comes from the dashboard's own model. Do not enter personal information.</p>
            </div>
          </div>
        </aside>
      </div>

      <p class="note" id="campaignRule"></p>
      <div class="screening-boundary"><strong>ⓘ</strong><span><strong>This is a screening shortlist, not a buying recommendation.</strong> The built-in candidate universe contains historical training anchors—not live ZAP inventory. Validate visibility, availability, format, price, and placement constraints in the field.</span></div>
    </section>

    <section id="workspace-methodology" class="workspace methodology-workspace" data-workspace-panel="methodology">
      <div class="methodology-intro"><p class="eyebrow">Evidence</p><h1>Methodology and model validation</h1><p class="subtitle">Technical evidence remains available without crowding the day-to-day location workflow.</p></div>
      <div class="methodology-grid">
        <div class="method-card">
          <h2>Training anchors</h2><p class="note" id="anchorValidationNote"></p>
          <div class="anchor-table"><table><thead><tr><th>Anchor</th><th>Observed</th><th>Held-out prediction</th><th title="Absolute percentage error when this anchor is excluded from training">Held-out error</th></tr></thead><tbody id="ranking"></tbody></table></div>
        </div>
        <div class="method-card">
          <h2>Model validation</h2><p class="note" id="audit"></p>
          <div id="validationSummary" class="evidence-grid"></div>
          <table><thead><tr><th>Model</th><th>MAE</th><th>MAPE</th><th>RMSE log</th></tr></thead><tbody id="metrics"></tbody></table>
          <p class="note" id="weakCases"></p>
        </div>
      </div>
    </section>
  </main>
  <script id="dashboardContext" type="application/json">__CONTEXT__</script>
  <script id="assistantConfig" type="application/json">__ASSISTANT_CONFIG__</script>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha384-cxOPjt7s7Iz04uaHJceBmS+qpjv2JkIHNVcuOrM+YHwZOmJGBXI00mdUXEq65HTH" crossorigin="anonymous"></script>
  <script src="https://unpkg.com/maplibre-gl@5.6.1/dist/maplibre-gl.js" integrity="sha384-/L1njH4bbgNt9Uk3HwJ272N9fxJzRBQCxhtwGkZiqgl+Nxpq2ETUNZhNMNV1RgyW" crossorigin="anonymous"></script>
  <script src="https://unpkg.com/@maplibre/maplibre-gl-leaflet@0.1.4/leaflet-maplibre-gl.js" integrity="sha384-tXYNKOHx4T02jMP7YYCtBxPIv1B5gaA5mcVPBzqMp6d7VzWzxJgI2aWF/nJLrQdS" crossorigin="anonymous"></script>
  <script>
    const ctx = JSON.parse(document.getElementById('dashboardContext').textContent);
    const anchors = ctx.anchors;
    const pois = ctx.pois;
    const model = ctx.model;
    let current = null;
    let customMarker = null;
    let shortlistMap = null;
    let shortlistMarker = null;
    let selectedCandidateKey = null;
    let savedCandidates = [];
    let lastAgentRun = null;
    const candidateStorageKey = 'amsterdam-location-agent-v2-candidates';

    const mapElement = document.getElementById('map');
    function showMapNotice(message, target = mapElement) {
      const notice = document.createElement('div');
      notice.className = 'map-load-error';
      notice.textContent = message;
      target.appendChild(notice);
    }
    function supportsWebGL() {
      try {
        const canvas = document.createElement('canvas');
        return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'));
      } catch (error) {
        return false;
      }
    }
    function addBasemap(targetMap, noticeTarget) {
      if (typeof L.maplibreGL !== 'function' || !supportsWebGL()) {
        showMapNotice('The vector basemap is unavailable. Location markers and the evaluator remain available.', noticeTarget);
        return;
      }
      try {
        L.maplibreGL({style: 'https://tiles.openfreemap.org/styles/positron'}).addTo(targetMap);
        if (targetMap.attributionControl) {
          targetMap.attributionControl.addAttribution(
            '<a href="https://openfreemap.org/" target="_blank" rel="noopener">OpenFreeMap</a> | ' +
            '<a href="https://www.openmaptiles.org/" target="_blank" rel="noopener">OpenMapTiles</a> | ' +
            'Data from <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a>'
          );
        }
      } catch (error) {
        showMapNotice('The vector basemap could not start. Location markers remain available.', noticeTarget);
      }
    }
    let map = null;
    if (typeof L === 'object') {
      map = L.map('map').setView([52.3676, 4.9041], 12);
      addBasemap(map, mapElement);
    } else {
      showMapNotice('The map library could not load. The location evaluator and decision assistant remain available.');
    }

    function fmt(value) { return Math.round(value).toLocaleString('en-US'); }
    function escapeHtml(value) {
      return String(value)
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
    }
    function compactFmt(value) {
      const numeric = Number(value) || 0;
      if (numeric >= 1_000_000) return `${(numeric / 1_000_000).toFixed(numeric >= 10_000_000 ? 0 : 2).replace(/\.0+$/, '')}m`;
      if (numeric >= 1_000) return `${Math.round(numeric / 1_000)}k`;
      return fmt(numeric);
    }
    function ensureShortlistMap() {
      if (shortlistMap || typeof L !== 'object') return;
      const target = document.getElementById('shortlistMap');
      shortlistMap = L.map(target, {zoomControl: true, attributionControl: false}).setView([52.3735, 4.895], 14);
      addBasemap(shortlistMap, target);
    }
    function activateWorkspace(name) {
      document.querySelectorAll('.workspace-tab').forEach(tab => {
        tab.setAttribute('aria-selected', String(tab.dataset.workspace === name));
      });
      document.querySelectorAll('[data-workspace-panel]').forEach(panel => {
        panel.classList.toggle('active', panel.dataset.workspacePanel === name);
      });
      requestAnimationFrame(() => {
        if (name === 'explore' && map) map.invalidateSize();
        if (name === 'shortlist') {
          ensureShortlistMap();
          if (shortlistMap) shortlistMap.invalidateSize();
          const selected = savedCandidates.find(item => candidateKey(item) === selectedCandidateKey)
            || lastAgentRun?.selected?.[0]
            || savedCandidates[0];
          if (selected) updateShortlistDetail(selected);
        }
      });
    }
    function log1p(value) { return Math.log1p(Math.max(Number(value) || 0, 0)); }
    function expm1(value) { return Math.max(Math.expm1(value), 0); }
    function hav(lat1, lon1, lat2, lon2) {
      const r = 6371000;
      const dLat = (lat2 - lat1) * Math.PI / 180;
      const dLon = (lon2 - lon1) * Math.PI / 180;
      const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) * Math.sin(dLon / 2) ** 2;
      return 2 * r * Math.asin(Math.sqrt(a));
    }
    function countNearby(lat, lon, radius, category) {
      let total = 0;
      for (const point of pois) {
        if (point[2] === category && hav(lat, lon, point[0], point[1]) <= radius) total += 1;
      }
      return total;
    }
    function countMatching(lat, lon, radius, category, subtypes) {
      let total = 0;
      for (const point of pois) {
        if (point[2] === category && subtypes.includes(point[3]) && hav(lat, lon, point[0], point[1]) <= radius) total += 1;
      }
      return total;
    }
    function nearestTransit(lat, lon) {
      let best = 9999;
      for (const point of pois) {
        if (point[2] === 'transit') best = Math.min(best, hav(lat, lon, point[0], point[1]));
      }
      return best;
    }
    function nearbyAnchorExposure(lat, lon) {
      let weighted = 0;
      let total = 0;
      let nearest = {name: '', distance: 9999};
      for (const anchor of anchors) {
        const distance = hav(lat, lon, anchor.lat, anchor.lon);
        if (distance < nearest.distance) nearest = {name: anchor.name, distance};
        const weight = 1 / Math.max(distance, 80);
        weighted += anchor.actual * weight;
        total += weight;
      }
      return {
        exposure: total ? weighted / total : 0,
        nearestName: nearest.name,
        nearestDistance: nearest.distance
      };
    }
    function inRing(lon, lat, ring) {
      let inside = false;
      for (let i = 0; i < ring.length; i++) {
        const [x1, y1] = ring[i];
        const [x2, y2] = ring[(i + 1) % ring.length];
        if (((y1 > lat) !== (y2 > lat)) && lon < (x2 - x1) * (lat - y1) / ((y2 - y1) || 1e-15) + x1) inside = !inside;
      }
      return inside;
    }
    function inPolygon(lon, lat, polygon) {
      if (!polygon.length || !inRing(lon, lat, polygon[0])) return false;
      return !polygon.slice(1).some(ring => inRing(lon, lat, ring));
    }
    function shoppingArea(lat, lon) {
      for (const area of ctx.shoppingAreas) {
        const geom = area.geometry;
        if (!geom) continue;
        if (geom.type === 'Polygon' && inPolygon(lon, lat, geom.coordinates)) return area;
        if (geom.type === 'MultiPolygon' && geom.coordinates.some(poly => inPolygon(lon, lat, poly))) return area;
      }
      return {name: '', category: ''};
    }
    function percentile(value, values, higher = true) {
      let lower = 0, equal = 0;
      for (const item of values) {
        if (item < value) lower += 1;
        if (item === value) equal += 1;
      }
      let pct = 100 * (lower + 0.5 * equal) / values.length;
      if (!higher) pct = 100 - pct;
      return Math.round(pct * 10) / 10;
    }
    function rawFeatureRow(lat, lon, name) {
      const area = shoppingArea(lat, lon);
      const nearby = nearbyAnchorExposure(lat, lon);
      const highStreetTypes = ['clothes', 'shoes', 'jewelry', 'department_store', 'gift', 'cosmetics', 'fashion_accessories'];
      const lodgingTypes = ['hotel', 'hostel', 'guest_house', 'apartment', 'motel'];
      const row = {
        name,
        lat,
        lon,
        retail: countNearby(lat, lon, 80, 'shop'),
        shop120: countNearby(lat, lon, 120, 'shop'),
        horeca: countNearby(lat, lon, 120, 'horeca'),
        horeca200: countNearby(lat, lon, 200, 'horeca'),
        transit: countNearby(lat, lon, 250, 'transit'),
        nearestTransit: Math.round(nearestTransit(lat, lon) * 10) / 10,
        tourism: countNearby(lat, lon, 300, 'tourism'),
        highStreetRetail: countMatching(lat, lon, 120, 'shop', highStreetTypes),
        lodging: countMatching(lat, lon, 500, 'tourism', lodgingTypes),
        nearbyAnchorExposure: Math.round(nearby.exposure),
        nearestAnchorName: nearby.nearestName,
        nearestAnchorDistance: Math.round(nearby.nearestDistance * 10) / 10,
        inShoppingArea: area.name ? 1 : 0,
        inKeyShoppingArea: area.category === 'K' ? 1 : 0,
        shoppingArea: area.name,
        shoppingAreaCategory: area.category
      };
      row.rawFeatures = {
        shop_count_80m: row.retail,
        horeca_count_120m: row.horeca,
        transit_stop_count_250m: row.transit,
        distance_to_nearest_transit_m: row.nearestTransit,
        tourism_poi_count_300m: row.tourism,
        in_official_shopping_area: row.inShoppingArea,
        high_street_shop_count_120m: row.highStreetRetail,
        in_key_shopping_area: row.inKeyShoppingArea,
        lodging_count_500m: row.lodging,
        horeca_count_200m: row.horeca200
      };
      row.retailPct = percentile(row.retail, ctx.trainingValues.shop_count_80m, true);
      row.horecaPct = percentile(row.horeca, ctx.trainingValues.horeca_count_120m, true);
      row.transitPct = percentile(row.transit, ctx.trainingValues.transit_stop_count_250m, true);
      row.tourismPct = percentile(row.tourism, ctx.trainingValues.tourism_poi_count_300m, true);
      row.nearbyAnchorPct = percentile(row.nearbyAnchorExposure, ctx.trainingValues.nearby_anchor_median_passers, true);
      return row;
    }
    function transform(row) {
      return model.features.map(spec => spec.transform === 'identity'
        ? Number(row.rawFeatures[spec.name] || 0)
        : log1p(row.rawFeatures[spec.name]));
    }
    function standardize(values) {
      return values.map((value, i) => (value - model.features[i].mean) / (model.features[i].std || 1));
    }
    function predictLog(xStd) {
      return model.coefficients[0] + xStd.reduce((sum, value, i) => sum + value * model.coefficients[i + 1], 0);
    }
    function featureDistance(a, b) {
      return Math.sqrt(a.reduce((sum, value, i) => sum + (value - b[i]) ** 2, 0) / a.length);
    }
    function comparableAnchors(xStd) {
      return anchors.map(anchor => {
        const aStd = standardize(transform(anchor));
        return {...anchor, featureDistance: featureDistance(xStd, aStd), geoDistance: hav(current?.lat || anchor.lat, current?.lon || anchor.lon, anchor.lat, anchor.lon)};
      }).sort((a, b) => a.featureDistance - b.featureDistance);
    }
    function evaluate(lat, lon, name) {
      const row = rawFeatureRow(lat, lon, name);
      const xStd = standardize(transform(row));
      const predLog = predictLog(xStd);
      const novelty = Math.max(0, Math.max(...xStd.map(Math.abs)) - 2);
      const intervalScale = model.intervalLogMargin * (1 + 0.25 * novelty);
      const predicted = expm1(predLog);
      const low = expm1(predLog - intervalScale);
      const high = expm1(predLog + intervalScale);
      current = row;
      const allComps = comparableAnchors(xStd);
      const comps = allComps.slice(0, 3);
      const comparableError = comps.reduce((sum, item) => sum + (item.looPctError || 0.75), 0) / comps.length;
      const variability = comps.reduce((sum, item) => sum + (item.variability || 0.25), 0) / comps.length;
      const meanAbsZ = xStd.reduce((sum, value) => sum + Math.abs(value), 0) / xStd.length;
      const maxAbsZ = Math.max(...xStd.map(Math.abs));
      const widthRatio = (high - low) / Math.max(predicted, 1);
      const outsideFeatureCount = model.features.filter(spec => {
        const value = Number(row.rawFeatures[spec.name] || 0);
        const range = ctx.modelFeatureRanges[spec.name];
        return value < range.min || value > range.max;
      }).length;
      const supportCount = allComps.filter(item => item.featureDistance <= ctx.featureSupport.typicalThreshold).length;
      const jointSimilarityPct = percentile(
        allComps[0]?.featureDistance ?? 999,
        ctx.featureSupport.nearestDistances,
        false
      );
      current = {
        ...row,
        predicted,
        low,
        high,
        comparables: comps,
        comparableError,
        variability,
        meanAbsZ,
        maxAbsZ,
        widthRatio,
        outsideFeatureCount,
        supportCount,
        jointSimilarityPct
      };
      return current;
    }
    function bar(labelText, value) {
      return `<div class="bar-row"><span>${labelText}</span><div class="bar"><span style="width:${Math.max(0, Math.min(100, value))}%"></span></div><span>${Math.round(value)}</span></div>`;
    }
    function renderResult(result) {
      const area = result.shoppingArea || 'Outside official shopping area';
      const reliability = reliabilityLevel(result);
      document.getElementById('candidateResult').innerHTML = `
        <div class="result-header"><div><p class="eyebrow">Current candidate</p><h2>${escapeHtml(result.name)}</h2></div><span class="reliability-badge ${reliability.className}">${reliability.label} reliability</span></div>
        <div class="estimate-block"><strong>${compactFmt(result.predicted)}</strong><span>estimated typical weekly passers · approximate 80% interval ${compactFmt(result.low)}–${compactFmt(result.high)}</span></div>
        <div class="bars">${bar('Retail', result.retailPct)}${bar('Horeca', result.horecaPct)}${bar('Transit', result.transitPct)}${bar('Tourism', result.tourismPct)}</div>
        <details class="evidence-details">
          <summary>Reliability Evidence and comparable locations</summary>
          <div class="metrics">
            <div class="metric"><span>Nearest comparable anchor</span><strong>${escapeHtml(result.comparables[0]?.name || 'n/a')}</strong></div>
            <div class="metric"><span>Shopping context</span><strong>${escapeHtml(area)}</strong></div>
          </div>
          <div class="evidence-grid">
            <div class="evidence"><span>Comparable-anchor support</span><strong>${result.comparables[0]?.featureDistance.toFixed(2) ?? 'n/a'} feature distance</strong><span>${result.supportCount} anchor${result.supportCount === 1 ? '' : 's'} within the typical threshold of ${ctx.featureSupport.typicalThreshold.toFixed(2)}.</span></div>
            <div class="evidence"><span>Similar-anchor validation error</span><strong>${Math.round(result.comparableError * 100)}% average error</strong><span>Average held-out miss among the three nearest feature matches.</span></div>
            <div class="evidence"><span>Historical stability</span><strong>${Math.round(result.variability * 100)}% weekly spread</strong><span>Comparable anchors' middle 50% of historical weeks as a share of their median.</span></div>
            <div class="evidence"><span>Training range check</span><strong>${result.outsideFeatureCount} of ${model.features.length} inputs outside range</strong><span>Feature combination is ${coverageText(result.jointSimilarityPct)}.</span></div>
          </div>
          <p class="note">Comparable anchors: ${result.comparables.map(item => `${escapeHtml(item.name)} (${fmt(item.actual)}, ${Math.round(item.geoDistance)}m)`).join(', ')}</p>
        </details>
      `;
    }
    function placeCustomMarker(result) {
      if (!map || typeof L !== 'object') return;
      if (customMarker) customMarker.remove();
      customMarker = L.marker([result.lat, result.lon]).addTo(map);
      customMarker.bindPopup(`<strong>${escapeHtml(result.name)}</strong><br>Predicted weekly passers: ${fmt(result.predicted)}<br>Interval: ${fmt(result.low)}-${fmt(result.high)}`).openPopup();
    }
    function isSupportedCoordinate(lat, lon) {
      return Number.isFinite(lat) && Number.isFinite(lon) && lat >= 52.30 && lat <= 52.43 && lon >= 4.75 && lon <= 5.05;
    }
    function runEvaluation() {
      const lat = Number(document.getElementById('latInput').value);
      const lon = Number(document.getElementById('lonInput').value);
      const name = document.getElementById('candidateName').value || 'Custom candidate';
      if (!isSupportedCoordinate(lat, lon)) {
        document.getElementById('exploreMessage').textContent = 'Enter a coordinate inside the supported Amsterdam area: latitude 52.30–52.43 and longitude 4.75–5.05.';
        return;
      }
      const result = evaluate(lat, lon, name);
      renderResult(result);
      placeCustomMarker(result);
      renderSuggestions(result);
      document.getElementById('exploreMessage').textContent = '';
    }
    const featureMeta = {
      shop_count_80m: {label: 'Nearby retail', value: row => `${row.retail} shops within 80m`},
      horeca_count_120m: {label: 'Immediate horeca', value: row => `${row.horeca} venues within 120m`},
      transit_stop_count_250m: {label: 'Nearby transit', value: row => `${row.transit} stops within 250m`},
      distance_to_nearest_transit_m: {label: 'Transit distance', value: row => `${Math.round(row.nearestTransit)}m to the nearest stop`},
      tourism_poi_count_300m: {label: 'Tourism context', value: row => `${row.tourism} tourism or historic POIs within 300m`},
      in_official_shopping_area: {label: 'Shopping-area status', value: row => row.inShoppingArea ? 'inside an official shopping area' : 'outside an official shopping area'},
      high_street_shop_count_120m: {label: 'High-street retail', value: row => `${row.highStreetRetail} high-street shops within 120m`},
      in_key_shopping_area: {label: 'Key shopping district', value: row => row.inKeyShoppingArea ? 'inside a key shopping district' : 'outside a key shopping district'},
      lodging_count_500m: {label: 'Lodging context', value: row => `${row.lodging} lodging POIs within 500m`},
      horeca_count_200m: {label: 'Wider horeca', value: row => `${row.horeca200} venues within 200m`}
    };
    function contributionDirection(value) {
      if (value > 0.04) return 'pushes the estimate upward';
      if (value < -0.04) return 'pulls the estimate downward';
      return 'has little effect on the estimate';
    }
    function modelContributions(row) {
      const xStd = standardize(transform(row));
      return model.features.map((spec, index) => ({
        name: spec.name,
        label: featureMeta[spec.name]?.label || spec.name.replaceAll('_', ' '),
        value: featureMeta[spec.name]?.value(row) || String(row.rawFeatures[spec.name] || 0),
        contribution: xStd[index] * model.coefficients[index + 1]
      })).sort((left, right) => Math.abs(right.contribution) - Math.abs(left.contribution));
    }
    function outOfRangeFeatures(row) {
      return model.features.filter(spec => {
        const value = Number(row.rawFeatures[spec.name] || 0);
        const range = ctx.modelFeatureRanges[spec.name];
        return value < range.min || value > range.max;
      }).map(spec => {
        const value = Number(row.rawFeatures[spec.name] || 0);
        const range = ctx.modelFeatureRanges[spec.name];
        return {
          label: featureMeta[spec.name]?.label || spec.name.replaceAll('_', ' '),
          value,
          min: range.min,
          max: range.max
        };
      });
    }
    function reliabilityFlagDetails(row) {
      const flags = [];
      if (row.comparableError > 0.75) {
        flags.push({
          label: 'similar-anchor validation error',
          detail: `${Math.round(row.comparableError * 100)}% average held-out error exceeds the 75% caution threshold.`
        });
      }
      if (row.variability > 0.45) {
        flags.push({
          label: 'historical variability',
          detail: `${Math.round(row.variability * 100)}% weekly spread exceeds the 45% caution threshold.`
        });
      }
      if (row.outsideFeatureCount > 0) {
        flags.push({
          label: 'inputs outside the training range',
          detail: `${row.outsideFeatureCount} of ${model.features.length} model inputs fall outside values observed in training.`
        });
      }
      if (row.supportCount === 0 || row.jointSimilarityPct < 25) {
        const supportText = row.supportCount === 0
          ? 'No anchor is within the typical feature-match threshold'
          : `${row.supportCount} anchor${row.supportCount === 1 ? '' : 's'} fall within the typical feature-match threshold`;
        flags.push({
          label: 'limited training coverage',
          detail: `${supportText}; the feature combination is ${coverageText(row.jointSimilarityPct)}.`
        });
      }
      return flags;
    }
    function reliabilityFlags(row) {
      return reliabilityFlagDetails(row).map(item => item.label);
    }
    function reliabilityLevel(row) {
      const cautionCount = reliabilityFlagDetails(row).length;
      if (cautionCount === 0) return {label: 'Strong', className: 'strong', caution: 'No caution threshold triggered'};
      if (cautionCount <= 2) return {label: 'Moderate', className: 'moderate', caution: `${cautionCount} caution signal${cautionCount === 1 ? '' : 's'}`};
      return {label: 'Weak', className: 'weak', caution: `${cautionCount} caution signals`};
    }
    function candidateKey(row) {
      return `${Number(row.lat).toFixed(6)},${Number(row.lon).toFixed(6)}`;
    }
    function candidateSnapshot(row) {
      return JSON.parse(JSON.stringify(row));
    }
    function persistCandidates() {
      try {
        localStorage.setItem(candidateStorageKey, JSON.stringify(savedCandidates));
      } catch (error) {
        // The workspace still works for this session when browser storage is unavailable.
      }
    }
    function restoreCandidates() {
      try {
        const restored = JSON.parse(localStorage.getItem(candidateStorageKey) || '[]');
        if (Array.isArray(restored)) savedCandidates = restored.slice(0, 12);
      } catch (error) {
        savedCandidates = [];
      }
    }
    function evidenceSummary(row) {
      const flags = reliabilityFlagDetails(row);
      return flags.length ? `${flags.length} caution${flags.length === 1 ? '' : 's'}` : 'No cautions triggered';
    }
    function evidenceDetailHtml(row) {
      const flags = reliabilityFlagDetails(row);
      if (!flags.length) {
        return '<div><strong>No cautions triggered.</strong> None of the four local evidence checks crosses its caution threshold. This supports screening use but does not guarantee prediction accuracy.</div>';
      }
      return flags.map(item => `<div><strong>${escapeHtml(item.label.charAt(0).toUpperCase() + item.label.slice(1))}:</strong> ${escapeHtml(item.detail)}</div>`).join('');
    }
    function updateShortlistDetail(row) {
      if (!row) return;
      selectedCandidateKey = candidateKey(row);
      current = candidateSnapshot(row);
      const ordered = rankCandidates(savedCandidates);
      const index = ordered.findIndex(item => candidateKey(item) === selectedCandidateKey);
      const selectedIndex = lastAgentRun?.selected.findIndex(item => candidateKey(item) === selectedCandidateKey) ?? -1;
      const isEligible = Boolean(lastAgentRun?.eligible.some(item => candidateKey(item) === selectedCandidateKey));
      const status = selectedIndex >= 0 ? 'Shortlisted' : isEligible ? 'Eligible' : 'Excluded';
      const reliability = reliabilityLevel(row);
      const caution = reliabilityFlagDetails(row)[0]?.label || 'No caution threshold triggered';
      document.getElementById('detailRank').textContent = selectedIndex >= 0 ? `Rank #${selectedIndex + 1}` : index >= 0 ? `Candidate #${index + 1}` : status;
      document.getElementById('detailStatus').textContent = status;
      document.getElementById('detailName').textContent = row.name;
      document.getElementById('detailCoordinates').textContent = `${Number(row.lat).toFixed(4)}, ${Number(row.lon).toFixed(4)}${row.shoppingArea ? ` · ${row.shoppingArea}` : ' · Amsterdam'}`;
      document.getElementById('detailEstimate').textContent = compactFmt(row.predicted);
      document.getElementById('detailInterval').textContent = `Approx. 80% interval ${compactFmt(row.low)}–${compactFmt(row.high)}`;
      document.getElementById('detailReliability').textContent = `Reliability: ${reliability.label}`;
      document.getElementById('detailCaution').textContent = caution;
      document.getElementById('candidateName').value = row.name;
      document.getElementById('latInput').value = Number(row.lat).toFixed(6);
      document.getElementById('lonInput').value = Number(row.lon).toFixed(6);
      document.querySelectorAll('#savedCandidates .candidate-row').forEach(element => {
        element.classList.toggle('selected', element.dataset.key === selectedCandidateKey);
      });
      ensureShortlistMap();
      if (shortlistMap && typeof L === 'object') {
        if (shortlistMarker) shortlistMarker.remove();
        shortlistMarker = L.marker([row.lat, row.lon]).addTo(shortlistMap);
        shortlistMarker.bindPopup(`<strong>${escapeHtml(row.name)}</strong><br>${fmt(row.predicted)} estimated weekly passers`).openPopup();
        shortlistMap.setView([row.lat, row.lon], 15);
      }
      renderSuggestions(row);
    }
    function clearShortlistDetail() {
      selectedCandidateKey = null;
      document.getElementById('detailRank').textContent = 'No selection';
      document.getElementById('detailStatus').textContent = 'Add a candidate';
      document.getElementById('detailName').textContent = 'Nothing selected';
      document.getElementById('detailCoordinates').textContent = 'Choose a row to inspect its evidence.';
      document.getElementById('detailEstimate').textContent = '—';
      document.getElementById('detailInterval').textContent = 'Approx. 80% interval —';
      document.getElementById('detailReliability').textContent = 'Reliability: —';
      document.getElementById('detailCaution').textContent = 'Evidence pending';
      document.getElementById('suggestions').innerHTML = '';
    }
    function renderCandidateWorkspace() {
      const body = document.getElementById('savedCandidates');
      const table = document.querySelector('.candidate-table');
      const empty = document.getElementById('comparisonEmpty');
      const objectiveSummaryLabels = {
        exposure: 'Maximum exposure',
        tourism: 'Tourism',
        retail: 'Retail / high-street',
        transit: 'Transit / commuter'
      };
      document.getElementById('summaryObjective').textContent = objectiveSummaryLabels[campaignBrief().objective];
      document.getElementById('summaryPolicy').textContent = campaignBrief().evidencePolicy.charAt(0).toUpperCase() + campaignBrief().evidencePolicy.slice(1);
      if (!savedCandidates.length) {
        lastAgentRun = null;
        body.innerHTML = '';
        table.hidden = true;
        empty.hidden = false;
        document.getElementById('summarySelected').textContent = '0 locations';
        document.getElementById('candidateWorkspaceNote').textContent = 'No candidate locations yet.';
        clearShortlistDetail();
        return;
      }
      table.hidden = false;
      empty.hidden = true;
      lastAgentRun = buildShortlist(campaignBrief());
      const selectedKeys = new Set(lastAgentRun.selected.map(candidateKey));
      const eligibleKeys = new Set(lastAgentRun.eligible.map(candidateKey));
      const exclusionLookup = new Map(lastAgentRun.excluded.map(item => [candidateKey(item.candidate), item.reasons]));
      const ordered = rankCandidates(savedCandidates);
      if (!ordered.some(item => candidateKey(item) === selectedCandidateKey)) {
        selectedCandidateKey = candidateKey(lastAgentRun.selected[0] || ordered[0]);
      }
      document.getElementById('summarySelected').textContent = `${lastAgentRun.selected.length} location${lastAgentRun.selected.length === 1 ? '' : 's'}`;
      document.getElementById('candidateWorkspaceNote').textContent = `${lastAgentRun.eligible.length} eligible · ${lastAgentRun.excluded.length} excluded · ranked by predicted weekly exposure`;
      body.innerHTML = ordered.map((row, index) => {
        const key = candidateKey(row);
        const isShortlisted = selectedKeys.has(key);
        const isEligible = eligibleKeys.has(key);
        const status = isShortlisted ? 'Shortlisted' : isEligible ? 'Eligible' : 'Excluded';
        const statusClass = isShortlisted ? 'status-shortlisted' : isEligible ? 'status-eligible' : 'status-excluded';
        const reason = isShortlisted
          ? `Ranks ${lastAgentRun.selected.findIndex(item => candidateKey(item) === key) + 1} among eligible sites by predicted exposure.`
          : isEligible
            ? 'Passes the criteria but falls below the shortlist cutoff.'
            : (exclusionLookup.get(key) || ['Does not meet the current criteria.']).join('; ');
        const reliability = reliabilityLevel(row);
        return `
        <tr class="candidate-row ${key === selectedCandidateKey ? 'selected' : ''}" data-key="${key}" tabindex="0" aria-label="Inspect ${escapeHtml(row.name)}">
          <td><span class="candidate-rank">${index + 1}</span></td>
          <td><span class="candidate-name">${escapeHtml(row.name)}</span><span class="candidate-context">${escapeHtml(campaignFitText(row, lastAgentRun.brief.objective))}</span></td>
          <td><span class="weekly-estimate">${compactFmt(row.predicted)}</span><span class="weekly-unit">weekly passers</span></td>
          <td><div class="interval-visual"><div class="interval-track"><span></span></div><div class="interval-labels"><span>${compactFmt(row.low)}</span><span>${compactFmt(row.high)}</span></div></div></td>
          <td><div class="candidate-status-stack"><span class="reliability-badge ${reliability.className}">${reliability.label}</span><span class="status-label ${statusClass}">${status}</span></div></td>
          <td><div class="row-actions"><button class="evidence-trigger" data-key="${key}" aria-expanded="false" title="Show evidence" aria-label="Show evidence for ${escapeHtml(row.name)}">⌄</button><button class="text-button remove-candidate" data-key="${key}" title="Remove ${escapeHtml(row.name)}" aria-label="Remove ${escapeHtml(row.name)}">×</button></div></td>
        </tr>
        <tr class="evidence-detail-row" data-key="${key}" hidden>
          <td colspan="6"><div class="evidence-detail"><div><strong>Why this status:</strong> ${escapeHtml(reason)}</div>${evidenceDetailHtml(row)}</div></td>
        </tr>
      `}).join('');
      body.querySelectorAll('.candidate-row').forEach(rowElement => {
        rowElement.addEventListener('click', event => {
          if (event.target.closest('button')) return;
          const candidate = savedCandidates.find(item => candidateKey(item) === rowElement.dataset.key);
          if (candidate) updateShortlistDetail(candidate);
        });
        rowElement.addEventListener('keydown', event => {
          if (event.key !== 'Enter' && event.key !== ' ') return;
          event.preventDefault();
          const candidate = savedCandidates.find(item => candidateKey(item) === rowElement.dataset.key);
          if (candidate) updateShortlistDetail(candidate);
        });
      });
      body.querySelectorAll('.remove-candidate').forEach(button => {
        button.addEventListener('click', event => {
          event.stopPropagation();
          savedCandidates = savedCandidates.filter(item => candidateKey(item) !== button.dataset.key);
          lastAgentRun = null;
          persistCandidates();
          renderCandidateWorkspace();
        });
      });
      body.querySelectorAll('.evidence-trigger').forEach(button => {
        button.addEventListener('click', event => {
          event.stopPropagation();
          const detailRow = Array.from(body.querySelectorAll('.evidence-detail-row')).find(item => item.dataset.key === button.dataset.key);
          if (!detailRow) return;
          const willOpen = detailRow.hidden;
          detailRow.hidden = !willOpen;
          button.setAttribute('aria-expanded', String(willOpen));
          button.textContent = willOpen ? '⌃' : '⌄';
        });
      });
      const selected = savedCandidates.find(item => candidateKey(item) === selectedCandidateKey) || ordered[0];
      updateShortlistDetail(selected);
    }
    function saveCurrentCandidate() {
      if (!current) runEvaluation();
      const key = candidateKey(current);
      const existing = savedCandidates.findIndex(item => candidateKey(item) === key);
      if (existing >= 0) savedCandidates[existing] = candidateSnapshot(current);
      else if (savedCandidates.length < 12) savedCandidates.push(candidateSnapshot(current));
      lastAgentRun = null;
      persistCandidates();
      renderCandidateWorkspace();
      return existing >= 0 ? `Updated ${current.name} in the candidate workspace.` : `Saved ${current.name} to the candidate workspace.`;
    }
    function loadSampleCandidates() {
      const positions = [0, 0.25, 0.5, 0.75, 1].map(fraction => Math.round((anchors.length - 1) * fraction));
      const unique = [...new Set(positions)].map(index => anchors[index]);
      const selected = current ? candidateSnapshot(current) : null;
      for (const anchor of unique) {
        const candidate = evaluate(anchor.lat, anchor.lon, anchor.name);
        const key = candidateKey(candidate);
        const existing = savedCandidates.findIndex(item => candidateKey(item) === key);
        if (existing >= 0) savedCandidates[existing] = candidateSnapshot(candidate);
        else if (savedCandidates.length < 12) savedCandidates.push(candidateSnapshot(candidate));
      }
      lastAgentRun = null;
      if (selected) current = selected;
      persistCandidates();
      renderCandidateWorkspace();
      if (current) {
        renderResult(current);
        placeCustomMarker(current);
        renderSuggestions(current);
      }
      return `Loaded ${unique.length} training-anchor examples spanning different exposure levels and location contexts.`;
    }
    const objectiveLabels = {
      exposure: 'maximum weekly exposure',
      tourism: 'tourism awareness',
      retail: 'retail / high-street activity',
      transit: 'transit / commuter activity'
    };
    function campaignBrief() {
      return {
        objective: document.getElementById('campaignObjective').value,
        evidencePolicy: document.getElementById('evidencePolicy').value,
        shortlistSize: Math.max(1, Math.min(8, Number(document.getElementById('shortlistSize').value) || 3))
      };
    }
    function campaignRuleText(brief = campaignBrief()) {
      const contextRule = brief.objective === 'exposure'
        ? 'No context filter; eligible sites are ranked by predicted weekly exposure.'
        : `${objectiveLabels[brief.objective]} requires the matching context percentile to be at least 60.`;
      const evidenceRule = brief.evidencePolicy === 'strict'
        ? 'Strict evidence requires zero out-of-range inputs, comparable error <=75%, stability <=45%, a feature combination within training coverage, and at least one typical feature match.'
        : brief.evidencePolicy === 'balanced'
          ? 'Balanced evidence allows at most one out-of-range input, comparable error <=150%, and a feature combination that is not outside training coverage.'
          : 'Exploratory evidence does not exclude sites, but caution signals remain visible.';
      return `${contextRule} ${evidenceRule}`;
    }
    function renderCampaignRule() {
      document.getElementById('campaignRule').textContent = campaignRuleText();
    }
    function objectiveReasons(row, brief) {
      if (brief.objective === 'tourism' && row.tourismPct < 60) return [`tourism context is percentile ${Math.round(row.tourismPct)}, below 60`];
      if (brief.objective === 'retail' && row.retailPct < 60) return [`retail context is percentile ${Math.round(row.retailPct)}, below 60`];
      if (brief.objective === 'transit' && row.transitPct < 60) return [`transit context is percentile ${Math.round(row.transitPct)}, below 60`];
      return [];
    }
    function trainingCoverage(pct) {
      return pct >= 25 ? 'within' : pct >= 10 ? 'edge' : 'outside';
    }
    function coverageText(pct) {
      return {within: 'within training coverage', edge: 'at the edge of training coverage', outside: 'outside training coverage'}[trainingCoverage(pct)];
    }
    function evidenceReasons(row, brief) {
      const reasons = [];
      if (brief.evidencePolicy === 'strict') {
        if (row.outsideFeatureCount > 0) reasons.push(`${row.outsideFeatureCount} inputs outside training range`);
        if (row.comparableError > 0.75) reasons.push(`${Math.round(row.comparableError * 100)}% similar-anchor held-out error exceeds 75%`);
        if (row.variability > 0.45) reasons.push(`${Math.round(row.variability * 100)}% historical spread exceeds 45%`);
        if (row.jointSimilarityPct < 25) reasons.push(`feature combination is ${coverageText(row.jointSimilarityPct)}`);
        if (row.supportCount === 0) reasons.push('no anchor falls within the typical feature-match threshold');
      } else if (brief.evidencePolicy === 'balanced') {
        if (row.outsideFeatureCount > 1) reasons.push(`${row.outsideFeatureCount} inputs outside training range`);
        if (row.comparableError > 1.5) reasons.push(`${Math.round(row.comparableError * 100)}% similar-anchor held-out error exceeds 150%`);
        if (row.jointSimilarityPct < 10) reasons.push('feature combination is outside training coverage');
      }
      return reasons;
    }
    function filterCandidates(brief) {
      const eligible = [];
      const excluded = [];
      for (const row of savedCandidates) {
        const reasons = [...objectiveReasons(row, brief), ...evidenceReasons(row, brief)];
        if (reasons.length) excluded.push({candidate: row, reasons});
        else eligible.push(row);
      }
      return {eligible, excluded};
    }
    function extractCoordinates(question) {
      const numbers = (question.match(/-?\d+\.\d+/g) || []).map(Number);
      const pairs = [];
      let index = 0;
      while (index < numbers.length - 1) {
        const lat = numbers[index], lon = numbers[index + 1];
        if (lat >= 52.0 && lat <= 52.6 && lon >= 4.5 && lon <= 5.3) {
          if (!pairs.some(item => item[0] === lat && item[1] === lon)) pairs.push([lat, lon]);
          index += 2;
        } else {
          index += 1;
        }
      }
      return pairs;
    }
    function rankWithTiers(rows, brief) {
      const eligible = [];
      const excluded = [];
      for (const row of rows) {
        const reasons = [...objectiveReasons(row, brief), ...evidenceReasons(row, brief)];
        if (reasons.length) excluded.push({candidate: row, reasons});
        else eligible.push(row);
      }
      const ranked = [];
      let tier = 0;
      let previous = null;
      rankCandidates(eligible).forEach((row, index) => {
        if (previous === null || previous.predicted > row.high) tier += 1;
        ranked.push({rank: index + 1, tier, candidate: row});
        previous = row;
      });
      return {ranked, excluded};
    }
    function rankCandidates(rows) {
      return [...rows].sort((left, right) => right.predicted - left.predicted);
    }
    function buildShortlist(brief = campaignBrief()) {
      const filtered = filterCandidates(brief);
      const ranked = rankCandidates(filtered.eligible);
      const selected = ranked.slice(0, brief.shortlistSize);
      return {...filtered, ranked, selected, brief};
    }
    function renderSuggestions(row) {
      const brief = campaignBrief();
      const isSaved = savedCandidates.some(item => candidateKey(item) === candidateKey(row));
      const flags = reliabilityFlagDetails(row);
      const selectedKeys = new Set((lastAgentRun?.selected || []).map(candidateKey));
      const eligibleKeys = new Set((lastAgentRun?.eligible || []).map(candidateKey));
      const excludedKeys = new Set((lastAgentRun?.excluded || []).map(item => candidateKey(item.candidate)));
      const key = candidateKey(row);
      const statusQuestion = !isSaved
        ? 'Add this location to the shortlist builder'
        : excludedKeys.has(key)
          ? `Why was ${row.name} excluded?`
          : selectedKeys.has(key)
            ? `Why was ${row.name} shortlisted?`
            : eligibleKeys.has(key)
              ? `Why is ${row.name} eligible but not shortlisted?`
              : `Explain ${row.name}'s shortlist status`;
      const evidenceQuestion = flags.length
        ? `What are ${row.name}'s ${flags.length} caution signal${flags.length === 1 ? '' : 's'}?`
        : `Why does ${row.name} have no caution signals?`;
      const questions = [
        statusQuestion,
        evidenceQuestion,
        savedCandidates.length >= 2 ? 'Compare the top two candidates' : 'How reliable is this prediction?',
        brief.evidencePolicy === 'strict' ? 'What changes under a balanced evidence policy?' : 'What changes under a strict evidence policy?',
        'What should I check during field validation?'
      ];
      const container = document.getElementById('suggestions');
      container.innerHTML = '';
      questions.forEach(question => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'suggestion';
        button.textContent = question;
        button.addEventListener('click', () => {
          document.getElementById('askInput').value = question;
          runAgent();
        });
        container.appendChild(button);
      });
    }
    function addSection(sections, title, conclusion, evidence = [], action = '') {
      const lines = [`${title}: ${conclusion}`];
      evidence.forEach(item => lines.push(`- ${item}`));
      if (action) lines.push(`Next step: ${action}`);
      sections.push(lines.join('\n'));
    }
    function featureContribution(row, name) {
      return modelContributions(row).find(item => item.name === name);
    }
    function contributionEvidence(item) {
      const signed = `${item.contribution >= 0 ? '+' : ''}${item.contribution.toFixed(2)}`;
      return `${item.label}: ${item.value}; ${contributionDirection(item.contribution)} (${signed} on the model's log scale).`;
    }
    function answerEstimate(sections, row) {
      addSection(
        sections,
        'Exposure estimate',
        `The model estimates ${fmt(row.predicted)} typical weekly passers, with an approximate 80% prediction interval of ${fmt(row.low)}-${fmt(row.high)}.`,
        ['The target is the normal-week median observed across historical Crowdmonitor weeks, not a live count or a daily forecast.']
      );
    }
    function answerDrivers(sections, row) {
      const contributions = modelContributions(row);
      const positive = contributions.filter(item => item.contribution > 0.04).slice(0, 2);
      const negative = contributions.filter(item => item.contribution < -0.04).slice(0, 2);
      const exposurePct = percentile(row.predicted, anchors.map(anchor => anchor.actual), true);
      const position = exposurePct >= 70 ? 'toward the high end' : exposurePct <= 30 ? 'toward the low end' : 'near the middle';
      const evidence = [...positive, ...negative].map(contributionEvidence);
      if (!evidence.length) evidence.push('No individual feature makes a large contribution relative to the average training profile.');
      addSection(
        sections,
        'Main model drivers',
        `The estimate sits ${position} of observed training-anchor traffic, above about ${Math.round(exposurePct)}% of anchors.`,
        evidence,
        'Use these as model associations for site screening, not as proof that any feature causes pedestrian traffic.'
      );
    }
    function answerFeatures(sections, row, requested) {
      const evidence = [];
      if (requested.has('tourism')) {
        const item = featureContribution(row, 'tourism_poi_count_300m');
        evidence.push(`Tourism: ${row.tourism} eligible OSM tourism or historic POIs within 300m, percentile ${Math.round(row.tourismPct)}; ${row.tourism === 0 ? 'zero means the cached source contains no eligible POIs in that radius, not that there are no visitors.' : contributionDirection(item.contribution) + ` (${item.contribution >= 0 ? '+' : ''}${item.contribution.toFixed(2)} log contribution).`}`);
      }
      if (requested.has('retail')) {
        const item = featureContribution(row, 'shop_count_80m');
        evidence.push(`Retail: ${row.retail} shops within 80m, percentile ${Math.round(row.retailPct)}; ${contributionDirection(item.contribution)} (${item.contribution >= 0 ? '+' : ''}${item.contribution.toFixed(2)} log contribution).`);
      }
      if (requested.has('horeca')) {
        const near = featureContribution(row, 'horeca_count_120m');
        const wide = featureContribution(row, 'horeca_count_200m');
        evidence.push(`Horeca: ${row.horeca} venues within 120m and ${row.horeca200} within 200m, percentile ${Math.round(row.horecaPct)}. Their model contributions are ${near.contribution >= 0 ? '+' : ''}${near.contribution.toFixed(2)} and ${wide.contribution >= 0 ? '+' : ''}${wide.contribution.toFixed(2)}.`);
      }
      if (requested.has('transit')) {
        const stops = featureContribution(row, 'transit_stop_count_250m');
        const distance = featureContribution(row, 'distance_to_nearest_transit_m');
        evidence.push(`Transit: ${row.transit} stops within 250m and ${Math.round(row.nearestTransit)}m to the nearest stop, percentile ${Math.round(row.transitPct)}. Their model contributions are ${stops.contribution >= 0 ? '+' : ''}${stops.contribution.toFixed(2)} and ${distance.contribution >= 0 ? '+' : ''}${distance.contribution.toFixed(2)}.`);
      }
      if (requested.has('shopping')) {
        evidence.push(`Shopping area: this point is ${row.inShoppingArea ? `inside ${row.shoppingArea}` : 'outside an official shopping area'} and ${row.inKeyShoppingArea ? 'inside' : 'outside'} a key shopping district.`);
      }
      if (requested.has('lodging')) {
        const item = featureContribution(row, 'lodging_count_500m');
        evidence.push(`Lodging: ${row.lodging} lodging POIs within 500m; ${contributionDirection(item.contribution)} (${item.contribution >= 0 ? '+' : ''}${item.contribution.toFixed(2)} log contribution).`);
      }
      addSection(
        sections,
        'Feature explanation',
        'Each feature is measured from the cached location data and then interpreted through the fitted model.',
        evidence
      );
    }
    function answerReliability(sections, row) {
      const flags = reliabilityFlags(row);
      const conclusion = flags.length === 0
        ? 'The available local evidence is comparatively supportive, although the estimate remains a screening forecast.'
        : flags.length === 1
          ? `One check warrants caution: ${flags[0]}.`
          : `Several checks warrant caution: ${flags.join(', ')}.`;
      addSection(
        sections,
        'Reliability',
        conclusion,
        [
          `Prediction interval: ${fmt(row.low)}-${fmt(row.high)} weekly passers; this describes model uncertainty, not a guaranteed range.`,
          `Comparable anchors averaged ${Math.round(row.comparableError * 100)}% held-out error when each was tested as unseen.`,
          `Comparable anchors' middle 50% of historical weeks span ${Math.round(row.variability * 100)}% of their median; lower is more stable.`,
          `${row.outsideFeatureCount} of ${model.features.length} inputs are outside their observed training range, and the feature combination is ${coverageText(row.jointSimilarityPct)}.`
        ],
        flags.length ? 'Validate pedestrian flow and screen visibility before committing media budget.' : 'Use the estimate for shortlisting, then validate visibility and pedestrian flow before purchase.'
      );
    }
    function answerCautions(sections, row) {
      const flags = reliabilityFlagDetails(row);
      const evidence = flags.length
        ? flags.map(item => `${item.label.charAt(0).toUpperCase() + item.label.slice(1)}: ${item.detail}`)
        : ['Comparable-anchor error, historical variability, single-input training range, and feature-combination coverage are all within their caution thresholds.'];
      addSection(
        sections,
        'Caution signals',
        flags.length
          ? `${row.name} has ${flags.length} caution signal${flags.length === 1 ? '' : 's'}.`
          : `${row.name} has no caution signals under the current four evidence checks.`,
        evidence,
        flags.length
          ? 'Use the named issues to focus field validation; a caution is diagnostic evidence, not an automatic rejection under every policy.'
          : 'Still validate pedestrian direction, visibility, and local operating conditions before booking media.'
      );
    }
    function answerFieldValidation(sections, row) {
      const flags = reliabilityFlags(row);
      const checks = [
        'Observe pedestrian direction on both sides of the street and whether the proposed display faces the dominant flow.',
        'Check sight lines, viewing distance, obstructions, entrances, crossings, and likely dwell points.',
        'Take short manual counts in at least two relevant time windows and compare the order of magnitude with the weekly estimate.'
      ];
      if (flags.includes('historical variability')) checks.push('Repeat the check on more than one day because comparable anchors show elevated week-to-week variability.');
      if (flags.includes('inputs outside the training range') || flags.includes('limited training coverage')) checks.push('Document the local context carefully because this feature combination has limited support in the training anchors.');
      addSection(
        sections,
        'Field validation',
        `Validate ${row.name} before treating the shortlist status as a media-buying decision.`,
        checks,
        'Record the observation time, weather, route direction, and count method so candidates can be compared consistently.'
      );
    }
    function answerTrainingRange(sections, row) {
      const outside = outOfRangeFeatures(row);
      const evidence = outside.length
        ? outside.map(item => `${item.label}: ${item.value} versus training range ${item.min}-${item.max}.`)
        : [`Every individual input falls within its observed training range. The feature combination is ${coverageText(row.jointSimilarityPct)}, so in-range inputs do not automatically mean the overall combination is familiar.`];
      addSection(
        sections,
        'Training range',
        outside.length ? `${outside.length} model input${outside.length === 1 ? ' is' : 's are'} outside the observed range.` : 'No individual model input is outside its observed range.',
        evidence,
        outside.length ? 'Treat the estimate as extrapolation and inspect the out-of-range inputs before shortlisting.' : 'Use training coverage and comparable-anchor validation alongside this check.'
      );
    }
    function answerComparables(sections, row) {
      const closest = row.comparables[0];
      const delta = closest?.actual ? 100 * (row.predicted - closest.actual) / closest.actual : 0;
      addSection(
        sections,
        'Comparable anchors',
        `${closest?.name || 'No anchor'} is the closest match in the model's feature space, not necessarily the closest point on the map.`,
        [
          ...row.comparables.map(item => `${item.name}: feature distance ${item.featureDistance.toFixed(2)}, ${Math.round(item.geoDistance)}m away, observed median ${fmt(item.actual)} weekly passers.`),
          `The nearest anchor geographically is ${row.nearestAnchorName}, about ${Math.round(row.nearestAnchorDistance)}m away.`,
          closest ? `This candidate's estimate is ${Math.abs(Math.round(delta))}% ${delta >= 0 ? 'above' : 'below'} the closest feature match's observed median.` : ''
        ].filter(Boolean),
        'Compare local street direction, entrances, visibility, and pedestrian routing before treating an anchor as operationally equivalent.'
      );
    }
    function answerShortlist(sections, row) {
      const exposurePct = percentile(row.predicted, anchors.map(anchor => anchor.actual), true);
      const flags = reliabilityFlags(row);
      let conclusion;
      let action;
      if (exposurePct >= 65) {
        conclusion = flags.length
          ? 'Keep this on an exploratory shortlist: exposure potential is strong, but local evidence needs validation.'
          : 'Shortlist this location for field validation: exposure potential is strong and the available local evidence is supportive.';
        action = 'Check pedestrian direction, screen visibility, dwell time, and commercial availability before media buying.';
      } else if (exposurePct >= 35) {
        conclusion = 'Keep this as a secondary candidate rather than a priority exposure-led site.';
        action = 'Compare it with stronger candidates or retain it only if cost, audience fit, or geographic coverage adds value.';
      } else {
        conclusion = 'Do not prioritize this location for a campaign whose main objective is weekly pedestrian exposure.';
        action = 'Only retain it if a different campaign objective, such as local reach or lower inventory cost, outweighs exposure volume.';
      }
      addSection(
        sections,
        'Shortlist recommendation',
        conclusion,
        [
          `Estimated exposure is above about ${Math.round(exposurePct)}% of observed training anchors.`,
          flags.length ? `Caution signals: ${flags.join(', ')}.` : 'No current local evidence check crosses its caution threshold.',
          'This recommendation assumes weekly pedestrian exposure is the primary campaign objective.'
        ],
        action
      );
    }
    function answerScope(sections) {
      addSection(
        sections,
        'Assistant scope',
        'I can explain the selected location using the evaluator and its model evidence.',
        [
          'Supported: weekly exposure estimates, model drivers, reliability evidence, training-range checks, comparable anchors, and exposure-led shortlist suitability.',
          'Not supported by the current data: hourly or live traffic, audience demographics, CPM, media cost, screen visibility, campaign ROI, and inventory availability.'
        ]
      );
    }
    function unsupportedCategories(q) {
      const unsupported = [];
      if (/\b(?:hourly|per hour|every hour|daily traffic|per day|day of (?:the )?week|live|real[ -]?time|right now)\b/.test(q)) unsupported.push('hourly, daily, or live traffic');
      if (/\bdemographic|\baudience (?:profile|age|demographic|mix|composition)|\bage (?:group|profile|distribution)|\bgender\b|\bincome\b/.test(q)) unsupported.push('audience demographics');
      if (/\b(?:cpm|costs?|price|pricing|budget|roi|return on investment|buy|purchase)\b/.test(q)) unsupported.push('media economics or ROI');
      if (/\b(?:visibility|viewability|orientation|sight ?lines?|obstruct\w*)\b|\bsee (?:the|this|that) (?:screen|display|billboard|panel)\b|\b(?:screen|display|billboard|panel) (?:be )?(?:visible|seen)\b|\bwhich (?:way|direction)\b.*\bfac(?:e|es|ing)\b|\b(?:screen|display) (?:direction|facing)\b/.test(q)) unsupported.push('screen visibility or orientation');
      if (/\b(?:availability|inventory|vacancy|booking|book)\b|\bavailable (?:screen|space|slot|panel)|\b(?:screen|space|slot|panel)s? (?:is |are )?available\b/.test(q)) unsupported.push('inventory availability');
      return unsupported;
    }
    function answerUnsupported(sections, q) {
      const unsupported = unsupportedCategories(q);
      if (!unsupported.length) return false;
      addSection(
        sections,
        'Data boundary',
        `The current data cannot determine ${unsupported.join(', ')}.`,
        ['The model estimates typical weekly pedestrian exposure from historical anchors and location context only.'],
        'Use an inventory, audience, or field-audit source for this decision.'
      );
      return true;
    }
    function composeLocationAnswer(question, row = current) {
      const q = String(question || '').trim().toLowerCase();
      const sections = [];
      if (!q) {
        answerScope(sections);
        return sections.join('\n\n');
      }

      const requestedFeatures = new Set();
      if (/touris|historic|attraction/.test(q)) requestedFeatures.add('tourism');
      if (/retail|shop/.test(q)) requestedFeatures.add('retail');
      if (/horeca|restaurant|bar|cafe/.test(q)) requestedFeatures.add('horeca');
      if (/transit|transport|station|bus|tram|metro/.test(q)) requestedFeatures.add('transit');
      if (/shopping area|shopping district/.test(q)) requestedFeatures.add('shopping');
      if (/lodging|hotel|hostel/.test(q)) requestedFeatures.add('lodging');

      const asksEstimate = /how many|what(?:'s| is) the (?:prediction|estimate)|estimated weekly|predicted weekly|weekly passers|footfall estimate|traffic estimate/.test(q);
      const asksCautions = /caution|warning|risk flag|evidence issue/.test(q);
      const asksFieldValidation = /field validation|field check|site visit|check on site|validate on site/.test(q);
      const asksDrivers = !asksCautions && /driver|factor|model signal|contribution|explain (?:the )?estimate|why (?:is |does )?(?:this|the).*?(?:high|low|estimate|prediction)/.test(q);
      const asksReliability = !asksFieldValidation && /reliab|confidence|uncertain|accur|precision|error|trust|local evidence|validate/.test(q);
      const asksRange = /outside.*range|training range|coverage|extrapolat|out.of.range/.test(q);
      const asksComparable = /anchor|comparable|similar location|nearest|distance|how far|compare/.test(q);
      const asksShortlist = /shortlist|recommend|suitable|prioriti|worth|buying media|buy media|good location|campaign/.test(q);
      const asksScope = /what can you|what do you|help me with|answer range|your scope/.test(q);

      if (asksEstimate) answerEstimate(sections, row);
      if (asksCautions) answerCautions(sections, row);
      if (asksDrivers) answerDrivers(sections, row);
      if (requestedFeatures.size) answerFeatures(sections, row, requestedFeatures);
      if (asksReliability) answerReliability(sections, row);
      if (asksRange) answerTrainingRange(sections, row);
      if (asksComparable) answerComparables(sections, row);
      if (asksShortlist) answerShortlist(sections, row);
      if (asksFieldValidation) answerFieldValidation(sections, row);
      if (asksScope) answerScope(sections);
      const hadUnsupported = answerUnsupported(sections, q);
      if (!sections.length && !hadUnsupported) answerScope(sections);
      return sections.join('\n\n');
    }
    function answerQuestion() {
      if (!current) runEvaluation();
      const question = document.getElementById('askInput').value;
      const answer = composeLocationAnswer(question, current);
      document.getElementById('answer').textContent = answer;
      return answer;
    }
    function parseRequestedBrief(question) {
      const q = question.toLowerCase();
      const requested = {};
      if (/touris|visitor|attraction/.test(q)) requested.objective = 'tourism';
      else if (/retail|shop|high.street/.test(q)) requested.objective = 'retail';
      else if (/transit|commut|station/.test(q)) requested.objective = 'transit';
      else if (/maximum(?: weekly)? exposure|maximize exposure|exposure-led/.test(q)) requested.objective = 'exposure';
      if (/strict/.test(q)) requested.evidencePolicy = 'strict';
      else if (/explor/.test(q)) requested.evidencePolicy = 'exploratory';
      else if (/balanced/.test(q)) requested.evidencePolicy = 'balanced';
      const numberWords = {one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8};
      const numericMatch = q.match(/(?:top|shortlist(?: of)?|select|choose|build(?: a)?)\s+(?:a\s+)?([1-8])(?:\s|-|$)/)
        || q.match(/\b([1-8])(?:-site| site)/);
      if (numericMatch) requested.shortlistSize = Number(numericMatch[1]);
      else {
        for (const [word, value] of Object.entries(numberWords)) {
          if (new RegExp(`(?:top|shortlist(?: of)?|select|choose)\\s+${word}|\\b${word}[ -]site`).test(q)) {
            requested.shortlistSize = value;
            break;
          }
        }
      }
      return requested;
    }
    function applyRequestedBrief(requested) {
      const changes = [];
      if (requested.objective && requested.objective !== document.getElementById('campaignObjective').value) {
        document.getElementById('campaignObjective').value = requested.objective;
        changes.push(`objective=${requested.objective}`);
      }
      if (requested.evidencePolicy && requested.evidencePolicy !== document.getElementById('evidencePolicy').value) {
        document.getElementById('evidencePolicy').value = requested.evidencePolicy;
        changes.push(`evidence policy=${requested.evidencePolicy}`);
      }
      if (requested.shortlistSize && requested.shortlistSize !== Number(document.getElementById('shortlistSize').value)) {
        document.getElementById('shortlistSize').value = requested.shortlistSize;
        changes.push(`shortlist size=${requested.shortlistSize}`);
      }
      renderCampaignRule();
      renderCandidateWorkspace();
      if (current) renderSuggestions(current);
      return changes.length ? `Updated the campaign brief: ${changes.join(', ')}.` : 'Used the campaign brief already shown in the dashboard.';
    }
    function resolveCandidateReference(question) {
      const q = String(question || '').toLowerCase();
      const candidates = [...savedCandidates];
      if (current && !candidates.some(item => candidateKey(item) === candidateKey(current))) candidates.push(current);
      const matches = candidates
        .filter(item => q.includes(String(item.name || '').toLowerCase()))
        .sort((left, right) => String(right.name).length - String(left.name).length);
      if (matches.length) return {candidate: matches[0]};
      const explicitCandidate = String(question || '').match(/(?:map-selected\s+)?candidate\s*\d+/i);
      if (explicitCandidate) return {error: `I could not find ${explicitCandidate[0]} in the candidate table. Select or add that location, then ask again.`};
      return current ? {candidate: current} : {error: 'No location is currently available to explain.'};
    }
    function explainCandidateStatus(question) {
      const resolved = resolveCandidateReference(question);
      if (resolved.error) return resolved.error;
      const row = resolved.candidate;
      const key = candidateKey(row);
      if (!savedCandidates.some(item => candidateKey(item) === key)) {
        return `${row.name} is not in the candidate table. Add it before asking about shortlist status.`;
      }
      if (!lastAgentRun) lastAgentRun = buildShortlist(campaignBrief());
      const selectedIndex = lastAgentRun.selected.findIndex(item => candidateKey(item) === key);
      if (selectedIndex >= 0) {
        return `${row.name} is Shortlisted because it passed the current campaign criteria and ranks ${selectedIndex + 1} among the eligible sites by predicted weekly exposure. It occupies one of the maximum ${lastAgentRun.brief.shortlistSize} shortlist places. Shortlisted means priority for field validation, not a final media-buying recommendation.`;
      }
      const eligibleIndex = lastAgentRun.ranked.findIndex(item => candidateKey(item) === key);
      if (eligibleIndex >= 0) {
        return `${row.name} is Eligible because it passed the current campaign criteria, but it ranks ${eligibleIndex + 1} among eligible sites and falls outside the maximum ${lastAgentRun.brief.shortlistSize} shortlist places.`;
      }
      const excluded = lastAgentRun.excluded.find(item => candidateKey(item.candidate) === key);
      if (excluded) {
        return `${row.name} is Excluded under the current ${lastAgentRun.brief.evidencePolicy} policy because ${excluded.reasons.join('; ')}. Excluded means it does not pass the current screening rules, not that the physical location is inherently poor.`;
      }
      return `${row.name} has no status under the current candidate table.`;
    }
    function isModelLevelQuestion(q) {
      if (!/\bmodel\b|\bmodel's\b/.test(q)) return null;
      if (/\b(?:this|selected|current) (?:location|site|candidate|point|screen|estimate|prediction)\b|\bhere\b/.test(q)) return null;
      if (/error|accura|rmse|mape|reliab|precis|\brank|trained|how many anchors|validat/.test(q)) return 'metrics';
      return 'method';
    }
    function planAgentRequest(question) {
      const q = question.trim().toLowerCase();
      const steps = [];
      if (extractCoordinates(q).length >= 2 && !unsupportedCategories(q).length) return [{tool: 'rank_coordinates', args: {question}}];
      const modelLevel = isModelLevelQuestion(q);
      if (modelLevel === 'metrics') return [{tool: 'explain_model_validation'}];
      if (modelLevel === 'method') return [{tool: 'show_agent_scope', args: {method: true}}];
      const requestedBrief = parseRequestedBrief(q);
      if (/load.*sample|sample candidate|example candidate/.test(q)) steps.push({tool: 'load_sample_candidates'});
      if (/save|add (?:this|current)|remember/.test(q) && !/saved candidate/.test(q)) steps.push({tool: 'save_current_candidate'});
      if (/clear|remove all/.test(q) && /candidate|workspace/.test(q)) steps.push({tool: 'clear_candidate_workspace'});
      const asksSingleShortlist = /should.*this.*shortlist|this location.*shortlist|shortlist.*this location/.test(q);
      const asksCandidateStatus = /why (?:was|is).*?(?:shortlisted|eligible|excluded)|eligible but not shortlisted|shortlist status/.test(q);
      if (/compare|difference|best of (?:the )?saved/.test(q)) steps.push({tool: 'compare_saved_candidates'});
      if (/what.*change|switch.*policy|under (?:a )?(?:strict|balanced|exploratory)/.test(q) && Object.keys(requestedBrief).length) {
        steps.push({tool: 'set_campaign_brief', args: requestedBrief});
        steps.push({tool: 'build_shortlist'});
      }
      if (!asksSingleShortlist && !asksCandidateStatus && /shortlist|rank|top candidate|best candidate/.test(q)) {
        if (!steps.some(step => step.tool === 'set_campaign_brief')) steps.push({tool: 'set_campaign_brief', args: requestedBrief});
        if (!steps.some(step => step.tool === 'build_shortlist')) steps.push({tool: 'build_shortlist'});
      }
      if (asksCandidateStatus) {
        steps.push({tool: 'explain_candidate_status', args: {question}});
      } else if (/why.*(?:excluded|rejected|not selected)|explain.*exclusion|candidates excluded/.test(q)) {
        if (!steps.some(step => step.tool === 'build_shortlist') && !lastAgentRun) steps.push({tool: 'build_shortlist'});
        steps.push({tool: 'explain_exclusions', args: {question}});
      }
      const asksLocationEvidence = asksSingleShortlist || /reliab|confidence|uncertain|error|driver|factor|signal|caution|warning|contribution|touris|retail|horeca|transit|anchor|distance|training range|outside.*range|weekly passers|footfall estimate|field validation|site visit|what can you/.test(q);
      if (asksLocationEvidence && !steps.some(step => step.tool === 'build_shortlist')) {
        steps.push({tool: 'explain_current_location', args: {question}});
      }
      if (!steps.length) steps.push({tool: 'show_agent_scope'});
      return steps;
    }
    function campaignFitText(row, objective) {
      if (objective === 'tourism') return `Tourism p${Math.round(row.tourismPct)}`;
      if (objective === 'retail') return `Retail p${Math.round(row.retailPct)}`;
      if (objective === 'transit') return `Transit p${Math.round(row.transitPct)}`;
      return 'Exposure-led';
    }
    function executeAgentTool(step) {
      if (step.tool === 'rank_coordinates') {
        const question = step.args?.question || '';
        const points = extractCoordinates(question);
        const brief = step.args?.brief
          ? {...campaignBrief(), ...step.args.brief}
          : {...campaignBrief(), ...parseRequestedBrief(question)};
        const previousCurrent = current;
        const rows = [];
        const outsideArea = [];
        points.slice(0, 12).forEach(([lat, lon], index) => {
          const name = `Point ${index + 1} (${lat.toFixed(5)}, ${lon.toFixed(5)})`;
          if (isSupportedCoordinate(lat, lon)) rows.push(evaluate(lat, lon, name));
          else outsideArea.push(name);
        });
        current = previousCurrent;
        const result = rankWithTiers(rows, brief);
        const lines = [`Ranking under the ${brief.evidencePolicy} evidence policy, ${objectiveLabels[brief.objective].toLowerCase()} objective:`];
        result.ranked.forEach(item => {
          const row = item.candidate;
          lines.push(`${item.rank}. [tier ${item.tier}] ${row.name}: ${fmt(row.predicted)} (${fmt(row.low)}-${fmt(row.high)}); feature combination ${coverageText(row.jointSimilarityPct)}`);
        });
        result.excluded.forEach(item => lines.push(`Excluded ${item.candidate.name}: ${item.reasons.join('; ')}`));
        outsideArea.forEach(name => lines.push(`Not evaluated, outside the supported Amsterdam area: ${name}`));
        if (points.length > 12) lines.push('Only the first 12 coordinates were ranked.');
        lines.push('', 'Order of predicted typical weekly passers for screening, not a media-buying recommendation. Candidates in the same tier cannot be told apart: each estimate lies inside the next one\'s interval. These points were not saved to your workspace.');
        return {trace: ['extract_coordinates', 'evaluate_locations', 'rank_with_tiers'], message: lines.join('\n')};
      }
      if (step.tool === 'show_doc_answer') {
        const doc = step.args?.doc || {};
        if (doc.status !== 'answered') {
          return {trace: ['answer_from_docs'], message: 'The project documentation does not answer this clearly, so I will not guess. See the Methodology, Model card and Results pages, or ask about the selected location.'};
        }
        const sources = (doc.citations || []).map(item => item.label).join('; ');
        return {trace: ['answer_from_docs'], message: `${doc.answer}\n\nSources: ${sources}`};
      }
      if (step.tool === 'show_data_boundary') {
        const labels = (step.args?.fields || []).map(field => boundaryLabels[field] || field);
        return {
          trace: ['show_data_boundary'],
          message: `The current data cannot determine ${labels.join(', ')}. The model estimates typical weekly pedestrian exposure from historical anchors and location context only. Use an inventory, audience, or field-audit source for this decision.`
        };
      }
      if (step.tool === 'save_current_candidate') {
        return {trace: ['save_current_candidate'], message: saveCurrentCandidate()};
      }
      if (step.tool === 'load_sample_candidates') {
        return {trace: ['evaluate_sample_locations', 'save_candidates'], message: loadSampleCandidates()};
      }
      if (step.tool === 'clear_candidate_workspace') {
        savedCandidates = [];
        lastAgentRun = null;
        persistCandidates();
        renderCandidateWorkspace();
        return {trace: ['clear_candidate_workspace'], message: 'Cleared the candidate workspace.'};
      }
      if (step.tool === 'set_campaign_brief') {
        return {trace: ['parse_campaign_brief', 'set_campaign_brief'], message: applyRequestedBrief(step.args || {})};
      }
      if (step.tool === 'compare_saved_candidates') {
        if (savedCandidates.length < 2) {
          return {trace: ['compare_saved_candidates'], message: 'Comparison needs at least two candidate locations. Add another location or try the demo set.'};
        }
        const ranked = rankCandidates(savedCandidates);
        const leader = ranked[0];
        const runnerUp = ranked[1];
        const leadPct = runnerUp?.predicted ? Math.round(100 * (leader.predicted - runnerUp.predicted) / runnerUp.predicted) : 0;
        return {
          trace: ['read_candidate_workspace', 'compare_saved_candidates'],
          message: `The shortlist table is already ranked by predicted weekly exposure. ${leader.name} leads with ${fmt(leader.predicted)} weekly passers, ${leadPct}% above ${runnerUp.name} at ${fmt(runnerUp.predicted)}. ${leader.name} has ${evidenceSummary(leader)}; ${runnerUp.name} has ${evidenceSummary(runnerUp)}. Use the intervals and status reasons in the table before treating this as a final fieldwork priority.`
        };
      }
      if (step.tool === 'build_shortlist') {
        if (!savedCandidates.length) {
          return {trace: ['read_candidate_workspace'], message: 'The candidate workspace is empty. Save candidate locations or load samples before building a shortlist.'};
        }
        lastAgentRun = buildShortlist(campaignBrief());
        renderCandidateWorkspace();
        if (!lastAgentRun.selected.length) {
          return {
            trace: ['read_campaign_brief', 'filter_candidates', 'rank_candidates', 'generate_shortlist'],
            message: `No saved candidate passed the ${lastAgentRun.brief.evidencePolicy} evidence and ${objectiveLabels[lastAgentRun.brief.objective]} rules. ${lastAgentRun.excluded.length} candidate${lastAgentRun.excluded.length === 1 ? ' was' : 's were'} excluded; ask why they were excluded before relaxing the policy.`
          };
        }
        const names = lastAgentRun.selected.map((row, index) => `${index + 1}. ${row.name} (${fmt(row.predicted)})`).join('; ');
        return {
          trace: ['read_campaign_brief', 'filter_candidates', 'rank_candidates', 'generate_shortlist'],
          message: `Generated a ${lastAgentRun.brief.evidencePolicy} ${objectiveLabels[lastAgentRun.brief.objective]} shortlist. ${lastAgentRun.eligible.length} of ${savedCandidates.length} candidates were eligible. Selected: ${names}.`
        };
      }
      if (step.tool === 'explain_candidate_status') {
        return {trace: ['read_campaign_brief', 'read_candidate_status'], message: explainCandidateStatus(step.args?.question || '')};
      }
      if (step.tool === 'explain_exclusions') {
        if (!lastAgentRun) return {trace: ['explain_exclusions'], message: 'Build a shortlist first so exclusions can be tied to a specific campaign brief.'};
        if (!lastAgentRun.excluded.length) return {trace: ['explain_exclusions'], message: 'No candidates were excluded under the current campaign brief.'};
        const q = String(step.args?.question || '').toLowerCase();
        let matches = lastAgentRun.excluded;
        if (/this location|current location|this site/.test(q) && current) {
          matches = matches.filter(item => candidateKey(item.candidate) === candidateKey(current));
          if (!matches.length) {
            const isSelected = lastAgentRun.selected.some(item => candidateKey(item) === candidateKey(current));
            const isEligible = lastAgentRun.eligible.some(item => candidateKey(item) === candidateKey(current));
            if (isSelected) return {trace: ['read_current_status'], message: `${current.name} was not excluded. It is currently shortlisted for field validation.`};
            if (isEligible) return {trace: ['read_current_status'], message: `${current.name} passed the criteria but falls below the current shortlist cutoff.`};
            return {trace: ['read_current_status'], message: `${current.name} is not in the candidate table. Add it before asking about shortlist status.`};
          }
        } else {
          const named = matches.filter(item => q.includes(item.candidate.name.toLowerCase()));
          if (named.length) matches = named;
        }
        const details = matches.map(item => `${item.candidate.name}: ${item.reasons.join('; ')}`).join('\n- ');
        return {trace: ['read_last_shortlist', 'explain_exclusions'], message: `Excluded candidates:\n- ${details}`};
      }
      if (step.tool === 'explain_current_location') {
        if (!current) runEvaluation();
        const resolved = resolveCandidateReference(step.args?.question || '');
        if (resolved.error) return {trace: ['resolve_candidate_reference'], message: resolved.error};
        return {trace: ['resolve_candidate_reference', 'explain_model_evidence'], message: composeLocationAnswer(step.args?.question || '', resolved.candidate)};
      }
      if (step.tool === 'explain_model_validation') {
        const lines = (ctx.validationSummary || []).map(row => `- ${String(row.metric).replace(/_/g, ' ')}: ${row.value} (${row.detail})`);
        return {
          trace: ['explain_model_validation'],
          message: `Model-level validation across ${anchors.length} training anchors (each held-out prediction is made without training on that anchor):\n${lines.join('\n')}\n\nThe model is useful for relative screening and ranking but is not precise enough to replace fieldwork. Ask about a selected location for its own interval and evidence.`
        };
      }
      if (step.args?.method) {
        return {
          trace: ['show_agent_scope'],
          message: 'Methodology questions are answered in the project documentation (Methodology, Model card, and Results). In the dashboard I can save the current location, rank up to 12 typed coordinates, compare saved candidates, build a campaign shortlist, explain exclusions, report model-level validation, and answer evidence questions about the selected location. I cannot access inventory price, availability, demographics, screen visibility, or campaign ROI.'
        };
      }
      return {
        trace: ['show_agent_scope'],
        message: 'I can save the current location, load examples, rank up to 12 typed coordinates, compare saved candidates, build a campaign shortlist, explain exclusions, and answer evidence questions about the selected location. I cannot access inventory price, availability, demographics, screen visibility, or campaign ROI.'
      };
    }
    const assistantConfig = JSON.parse(document.getElementById('assistantConfig').textContent);
    const assistantEnabled = Boolean(assistantConfig.worker_url && assistantConfig.turnstile_site_key);
    const boundaryLabels = {
      media_buying_decision: 'media-buying decisions',
      price_or_cpm: 'media price or CPM',
      campaign_roi: 'campaign ROI or sales',
      inventory_availability: 'inventory availability',
      live_or_hourly_traffic: 'hourly, daily, or live traffic',
      audience_demographics: 'audience demographics',
      screen_visibility: 'screen visibility or orientation'
    };
    const fallbackNotes = {
      rate_limited: 'too many questions in the last minute',
      daily_limit: 'the daily question limit is reached',
      bot_check_failed: 'the bot check did not pass',
      bot_check_timeout: 'the bot check was not completed'
    };
    const CHECK_WAIT_MS = 15000;
    const INTERACTIVE_CHECK_WAIT_MS = 120000;
    let turnstileWidget = null;
    let turnstileWaiter = null;
    function setupAssistant() {
      if (!assistantEnabled) return;
      document.getElementById('assistantNote').hidden = false;
      window.onTurnstileLoad = () => {
        turnstileWidget = turnstile.render('#turnstileBox', {
          sitekey: assistantConfig.turnstile_site_key,
          execution: 'execute',
          appearance: 'interaction-only',
          callback: token => settleTurnstile(waiter => waiter.resolve(token)),
          'error-callback': () => { settleTurnstile(waiter => waiter.reject(new Error('bot_check_failed'))); return true; },
          'timeout-callback': () => settleTurnstile(waiter => waiter.reject(new Error('bot_check_timeout'))),
          // Turnstile wants a click: give the visitor time instead of falling back after a few seconds.
          'before-interactive-callback': () => {
            if (!turnstileWaiter) return;
            clearTimeout(turnstileWaiter.timer);
            turnstileWaiter.timer = setTimeout(() => settleTurnstile(waiter => waiter.reject(new Error('bot_check_timeout'))), INTERACTIVE_CHECK_WAIT_MS);
            document.getElementById('answer').textContent = 'Complete the check below to use Claude, or wait and the built-in rules will answer.';
          },
          'after-interactive-callback': () => {
            if (turnstileWaiter) document.getElementById('answer').textContent = 'Thinking…';
          }
        });
      };
      const script = document.createElement('script');
      script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit&onload=onTurnstileLoad';
      script.async = true;
      document.head.appendChild(script);
    }
    function settleTurnstile(finish) {
      const waiter = turnstileWaiter;
      if (!waiter) return;
      turnstileWaiter = null;
      clearTimeout(waiter.timer);
      finish(waiter);
    }
    function turnstileToken() {
      if (turnstileWidget === null || typeof turnstile === 'undefined') return Promise.reject(new Error('bot_check_unavailable'));
      return new Promise((resolve, reject) => {
        turnstileWaiter = {resolve, reject, timer: null};
        turnstileWaiter.timer = setTimeout(() => settleTurnstile(waiter => waiter.reject(new Error('bot_check_timeout'))), CHECK_WAIT_MS);
        turnstile.reset(turnstileWidget);
        turnstile.execute(turnstileWidget);
      });
    }
    async function askWorker(question) {
      const token = await turnstileToken();
      const response = await fetch(`${assistantConfig.worker_url.replace(/\/$/, '')}/ask`, {
        method: 'POST',
        headers: {'content-type': 'application/json'},
        body: JSON.stringify({question, token}),
        signal: AbortSignal.timeout(30000)
      });
      const body = await response.json();
      if (!response.ok || body.fallback) throw new Error(body.reason || `status ${response.status}`);
      return body;
    }
    function briefFromChoice(args) {
      const brief = {};
      if (args.objective) brief.objective = args.objective;
      if (args.evidence_policy) brief.evidencePolicy = args.evidence_policy;
      if (args.size) brief.shortlistSize = args.size;
      return brief;
    }
    function planFromChoice(choice, question) {
      const args = choice.args || {};
      switch (choice.tool) {
        case 'rank_coordinates': return [{tool: 'rank_coordinates', args: {question, brief: briefFromChoice(args)}}];
        case 'build_shortlist': return [{tool: 'set_campaign_brief', args: briefFromChoice(args)}, {tool: 'build_shortlist'}];
        case 'explain_exclusions':
          return lastAgentRun ? [{tool: 'explain_exclusions', args: {question}}] : [{tool: 'build_shortlist'}, {tool: 'explain_exclusions', args: {question}}];
        case 'explain_candidate_status': return [{tool: 'explain_candidate_status', args: {question}}];
        case 'compare_saved_candidates': return [{tool: 'compare_saved_candidates'}];
        case 'save_current_candidate': return [{tool: 'save_current_candidate'}];
        case 'load_sample_candidates': return [{tool: 'load_sample_candidates'}];
        case 'clear_candidate_workspace': return [{tool: 'clear_candidate_workspace'}];
        case 'explain_current_location': return [{tool: 'explain_current_location', args: {question}}];
        case 'model_validation': return [{tool: 'explain_model_validation'}];
        case 'answer_from_docs': return [{tool: 'show_doc_answer', args: {doc: choice.doc}}];
        case 'decline_unsupported': return [{tool: 'show_data_boundary', args: {fields: args.fields || []}}];
        default: return [{tool: 'show_agent_scope'}];
      }
    }
    async function runAgent() {
      if (!current) runEvaluation();
      const question = document.getElementById('askInput').value.trim();
      const answer = document.getElementById('answer');
      let plan = null;
      let fallbackReason = '';
      if (assistantEnabled && question) {
        answer.textContent = 'Thinking…';
        try {
          plan = planFromChoice(await askWorker(question), question);
        } catch (error) {
          fallbackReason = error.message;
        }
      }
      const routedBy = plan ? 'Claude' : 'rules';
      if (!plan) plan = planAgentRequest(question);
      const trace = ['plan_request'];
      const messages = [];
      for (const step of plan) {
        const result = executeAgentTool(step);
        trace.push(...result.trace);
        if (result.message) messages.push(result.message);
      }
      if (assistantEnabled && question) {
        const note = fallbackNotes[fallbackReason];
        messages.push(routedBy === 'Claude'
          ? '(Tool chosen by Claude.)'
          : `(Tool chosen by the built-in rules${note ? ` because ${note}` : ''}.)`);
      }
      answer.textContent = messages.join('\n\n');
      if (current) renderSuggestions(current);
      return {plan, trace, messages, routedBy};
    }
    function renderTables() {
      document.getElementById('anchorValidationNote').textContent = `Each row is tested as unseen: the model is trained on the other ${anchors.length - 1} anchors, then predicts this one. Held-out error is |observed - prediction| / observed.`;
      document.getElementById('ranking').innerHTML = anchors.map((anchor, index) => `
        <tr data-anchor-index="${index}">
          <td>${escapeHtml(anchor.name)}</td><td>${fmt(anchor.actual)}</td><td>${fmt(anchor.looPredicted)}</td><td>${Math.round(anchor.looPctError * 100)}%</td>
        </tr>
      `).join('');
      document.querySelectorAll('#ranking tr').forEach(row => {
        row.addEventListener('click', () => {
          const anchor = anchors[Number(row.dataset.anchorIndex)];
          if (!anchor) return;
          activateWorkspace('explore');
          document.getElementById('candidateName').value = anchor.name;
          document.getElementById('latInput').value = anchor.lat;
          document.getElementById('lonInput').value = anchor.lon;
          runEvaluation();
        });
      });
      document.getElementById('metrics').innerHTML = ctx.metrics.map(row => `
        <tr><td>${row.model}${Number(row.alpha) ? ` (${row.alpha})` : ''}</td><td>${fmt(Number(row.mae))}</td><td>${Math.round(Number(row.mape_pct))}%</td><td>${Number(row.rmse_log).toFixed(3)}</td></tr>
      `).join('');
      document.getElementById('validationSummary').innerHTML = ctx.validationSummary.map(row => `
        <div class="evidence"><span>${row.metric.replaceAll('_', ' ')}</span><strong>${row.value}</strong><span>${row.detail}</span></div>
      `).join('');
      document.getElementById('weakCases').textContent = `Largest held-out misses: ${ctx.residuals.slice(0, 3).map(row => `${row.location_name} (${row.loocv_absolute_percentage_error}%)`).join(', ')}. These are local model failures, not uncertainty percentages applied to every candidate.`;
      document.getElementById('audit').textContent = `Crowdmonitor weekly history: ${ctx.audit.weekly_dates} weeks, ${ctx.audit.first_week.slice(0, 10)} to ${ctx.audit.last_week.slice(0, 10)}; ${ctx.audit.usable_locations_with_coordinates} usable anchor locations with coordinates.`;
    }
    if (map && typeof L === 'object') {
      anchors.forEach(anchor => {
        const color = anchor.looPctError <= 0.25 ? '#0b7668' : anchor.looPctError <= 0.75 ? '#a35f13' : '#a33c2f';
        const marker = L.circleMarker([anchor.lat, anchor.lon], {
          radius: Math.max(5, Math.min(18, Math.sqrt(anchor.actual) / 42)),
          color,
          weight: 1,
          fillColor: color,
          fillOpacity: 0.58
        }).addTo(map);
        marker.bindPopup(`<strong>${escapeHtml(anchor.name)}</strong><br>Observed median weekly: ${fmt(anchor.actual)}<br>Held-out prediction: ${fmt(anchor.looPredicted)}<br>Held-out error: ${Math.round(anchor.looPctError * 100)}%`);
      });
      if (anchors.length) map.fitBounds(anchors.map(point => [point.lat, point.lon]), {padding: [24, 24]});
      map.on('click', event => {
        document.getElementById('candidateName').value = 'Map-selected candidate';
        document.getElementById('latInput').value = event.latlng.lat.toFixed(6);
        document.getElementById('lonInput').value = event.latlng.lng.toFixed(6);
        runEvaluation();
      });
    }
    document.querySelectorAll('.workspace-tab').forEach(tab => {
      tab.addEventListener('click', () => activateWorkspace(tab.dataset.workspace));
    });
    document.getElementById('evaluateBtn').addEventListener('click', runEvaluation);
    document.getElementById('sampleBtn').addEventListener('click', () => {
      const sample = anchors.find(item => item.name.includes('Kalverstraat')) || anchors[0];
      document.getElementById('candidateName').value = sample.name;
      document.getElementById('latInput').value = sample.lat;
      document.getElementById('lonInput').value = sample.lon;
      runEvaluation();
    });
    document.getElementById('saveCandidateBtn').addEventListener('click', () => {
      document.getElementById('exploreMessage').textContent = saveCurrentCandidate();
      renderSuggestions(current);
    });
    function loadDemosAndOpenShortlist() {
      loadSampleCandidates();
      activateWorkspace('shortlist');
      renderSuggestions(current);
    }
    document.getElementById('sampleCandidatesBtn').addEventListener('click', loadDemosAndOpenShortlist);
    document.getElementById('emptySampleCandidatesBtn').addEventListener('click', loadDemosAndOpenShortlist);
    document.getElementById('clearCandidatesBtn').addEventListener('click', () => {
      savedCandidates = [];
      lastAgentRun = null;
      persistCandidates();
      renderCandidateWorkspace();
      document.getElementById('answer').textContent = 'Cleared all candidate locations.';
    });
    document.getElementById('openShortlistBtn').addEventListener('click', () => activateWorkspace('shortlist'));
    document.getElementById('addAnotherCandidateBtn').addEventListener('click', () => activateWorkspace('explore'));
    ['campaignObjective', 'evidencePolicy'].forEach(id => {
      document.getElementById(id).addEventListener('change', () => {
        lastAgentRun = null;
        renderCampaignRule();
        renderCandidateWorkspace();
        if (current) renderSuggestions(current);
      });
    });
    document.getElementById('shortlistSize').addEventListener('input', () => {
      lastAgentRun = null;
      renderCandidateWorkspace();
      if (current) renderSuggestions(current);
    });
    document.getElementById('askBtn').addEventListener('click', runAgent);
    document.getElementById('askInput').addEventListener('keydown', event => {
      if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        runAgent();
      }
    });
    runEvaluation();
    restoreCandidates();
    renderCandidateWorkspace();
    renderCampaignRule();
    renderTables();
    setupAssistant();
  </script>
</body>
</html>
"""
    html = html_template.replace("__CONTEXT__", html_safe_json(context)).replace(
        "__ASSISTANT_CONFIG__", html_safe_json(assistant_config())
    )
    APP_DIR.mkdir(parents=True, exist_ok=True)
    (APP_DIR / "dashboard_agent.html").write_text(html, encoding="utf-8")
    print("Generated app/dashboard_agent.html")


if __name__ == "__main__":
    main()
