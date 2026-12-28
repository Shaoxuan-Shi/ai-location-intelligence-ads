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
  <title>Amsterdam Footfall Estimator | Location intelligence for outdoor advertising</title>
  <meta name="description" content="Estimate weekly pedestrian footfall for any point in Amsterdam and shortlist outdoor advertising sites for a field visit.">
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha384-sHL9NAb7lN7rfvG5lfHpm643Xkcjzp4jFvuavGOndn6pjVqS6ny56CAt3nsEVT4H" crossorigin="anonymous">
  <link rel="stylesheet" href="https://unpkg.com/maplibre-gl@5.6.1/dist/maplibre-gl.css" integrity="sha384-Nq6PQ+9vJPvw7U/VfDELyrWoGQMsy0gi6QShhaSrGzkpF5KkM40csg2leky+YMTd" crossorigin="anonymous">
  <style>
    @font-face {
      font-family: 'Overpass';
      font-weight: 100 900;
      font-display: swap;
      src: url('https://cdn.jsdelivr.net/npm/@fontsource-variable/overpass@6.0.1/files/overpass-latin-wght-normal.woff2') format('woff2');
    }
    :root {
      --blue: #12408f;
      --blue-dark: #0b2c66;
      --ink: #14213a;
      --muted: #51607a;
      --line: #c9d3e1;
      --border: #6f7f99;
      --pale: #edf2f9;
      --paler: #f7f9fc;
      --interval: #7f9fd6;
      --orange: #e07a1f;
      --caution: #9a4208;
      --ask-width: 440px;
      --header-height: 64px;
    }
    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    html { scroll-padding-top: calc(var(--header-height) + 16px); }
    body { margin: 0; background: #ffffff; color: var(--ink); font: 400 16px/1.45 Overpass, 'Helvetica Neue', Arial, sans-serif; font-variant-numeric: tabular-nums; }
    h1, h2, h3, p { margin: 0; }
    h1 { font-size: 38px; line-height: 1.12; font-weight: 800; text-wrap: balance; }
    h2 { font-size: 24px; line-height: 1.2; font-weight: 800; }
    h3 { font-size: 18px; line-height: 1.25; font-weight: 800; }
    a { color: var(--blue); }
    a:hover { color: var(--blue-dark); }
    button, input, select, textarea { font: inherit; color: inherit; }
    button { cursor: pointer; }
    button:disabled { cursor: default; opacity: .55; }
    :focus-visible { outline: 3px solid var(--orange); outline-offset: 2px; }
    .sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
    .muted { color: var(--muted); }
    .small { font-size: 14px; }

    .button { min-height: 46px; padding: 2px 20px 0; border: 2px solid var(--blue); border-radius: 6px; background: var(--blue); color: #ffffff; font-weight: 700; }
    .button:hover:not(:disabled) { background: var(--blue-dark); border-color: var(--blue-dark); }
    .button.quiet { background: transparent; color: var(--blue); }
    .button.quiet:hover:not(:disabled) { background: var(--pale); }
    .link-button { min-height: 44px; padding: 0; border: 0; background: none; color: var(--blue); font-weight: 700; text-decoration: underline; text-underline-offset: 3px; }
    .link-button:hover { color: var(--blue-dark); }
    .button-row { display: flex; flex-wrap: wrap; gap: 10px; }
    .field { min-height: 46px; padding: 2px 12px 0; border: 1px solid var(--border); border-radius: 6px; background: #ffffff; }
    select.field { height: 46px; padding: 2px 38px 0 12px; line-height: 1.2; appearance: none; -webkit-appearance: none; background: #ffffff url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='9' viewBox='0 0 14 9' fill='none' stroke='%2314213a' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M1.5 1.5l5.5 5.5 5.5-5.5'/%3E%3C/svg%3E") no-repeat right 12px center; }
    .plaque { display: inline-block; max-width: 100%; padding: 8px 16px 5px; border-radius: 4px; background: var(--blue); color: #ffffff; overflow-wrap: anywhere; }

    .app-header { position: sticky; top: 0; z-index: 1000; display: flex; align-items: center; gap: 0 40px; min-height: var(--header-height); padding: 0 32px; background: var(--blue); color: #ffffff; }
    .app-name { padding-top: 3px; font-size: 20px; font-weight: 800; }
    .workspace-tabs { display: flex; flex: 1; gap: 28px; align-self: stretch; }
    .workspace-tab { padding: 6px 0 0; border: 0; border-bottom: 4px solid transparent; background: none; color: #ffffff; }
    .workspace-tab:hover { border-bottom-color: var(--interval); }
    .workspace-tab[aria-current="page"] { border-bottom-color: #ffffff; font-weight: 700; }
    .ask-open-button { min-height: 44px; padding: 2px 24px 0; border: 0; border-radius: 6px; background: #ffffff; color: var(--blue); font-weight: 700; }
    .ask-open-button:hover { background: var(--pale); }
    .app-header :focus-visible { outline-color: #ffffff; }

    .workspace { display: none; }
    .workspace.active { display: block; }

    #workspace-explore.active { display: grid; grid-template-columns: minmax(420px, 620px) minmax(0, 1fr); grid-template-rows: auto 1fr; grid-template-areas: 'intro map' 'result map'; }
    .explore-intro { grid-area: intro; padding: 36px 40px 0 32px; }
    .explore-intro .lead { margin: 12px 0 22px; font-size: 18px; max-width: 54ch; }
    .location-form { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 12px 10px; }
    .location-form label { display: grid; gap: 4px; font-weight: 600; }
    .location-form .field { width: 100%; font-weight: 400; }
    .location-form .button { justify-self: start; }
    .form-hint { align-self: center; color: var(--muted); }
    .explore-message { display: flex; flex-wrap: wrap; align-items: center; gap: 0 14px; font-weight: 600; }
    #exploreMessage { margin-top: 14px; }
    #inputMessage { margin-top: 10px; color: var(--caution); }
    #inputMessage:empty, #exploreMessage:empty { display: none; }
    .explore-result { grid-area: result; padding: 26px 40px 48px 32px; }
    .result-card { padding-top: 24px; border-top: 2px solid var(--ink); }
    .estimate { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 16px; margin-top: 16px; font-size: 18px; }
    .estimate strong { font-size: 76px; line-height: 1; font-weight: 800; }
    .sensor-note { margin-top: 6px; color: var(--muted); }
    .result-card .checks { margin: 14px 0 24px; }
    .result-actions { margin-top: 24px; }
    .explore-map { grid-area: map; position: sticky; top: var(--header-height); height: calc(100vh - var(--header-height)); min-height: 420px; background: var(--pale); }
    #map { position: absolute; inset: 0; background: var(--pale); font: inherit; z-index: 0; }
    .map-legend { position: absolute; right: 12px; top: 12px; z-index: 1; padding: 9px 14px 6px; border-radius: 6px; background: #ffffff; font-size: 14px; pointer-events: none; }
    .map-legend div { display: flex; align-items: center; gap: 8px; }
    .map-legend svg { flex: none; }
    .leaflet-container .leaflet-control-attribution { font-size: 12px; }
    .leaflet-popup-content { font: 400 15px/1.4 Overpass, sans-serif; }
    .leaflet-popup-content-wrapper { border-radius: 6px; }
    .leaflet-container a.leaflet-popup-close-button { width: 32px; height: 32px; font-size: 20px; line-height: 32px; }
    .leaflet-popup-content { padding-right: 14px; }

    .checks > summary { display: flex; flex-wrap: wrap; gap: 0 10px; align-items: center; min-height: 44px; font-weight: 700; cursor: pointer; list-style: none; }
    .checks > summary::-webkit-details-marker { display: none; }
    .checks .toggle-label { color: var(--blue); text-decoration: underline; text-underline-offset: 3px; }
    .checks .toggle-label::after { content: 'See why'; }
    .checks[open] .toggle-label::after { content: 'Hide'; }
    .caution-text { color: var(--caution); }
    .check-list, .similar-sites { margin: 0; padding: 0; list-style: none; }
    .check-list li { display: grid; grid-template-columns: 24px minmax(0, 1fr); gap: 0 14px; padding: 13px 0; border-top: 1px solid var(--line); }
    .check-list strong { display: block; }
    .check-list .small { color: var(--muted); }
    .similar-sites { margin-top: 6px; }
    .similar-heading { margin-top: 14px; }
    .similar-sites li { border-top: 1px solid var(--line); }
    .similar-site { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0 16px; width: 100%; min-height: 44px; padding: 10px 0 7px; border: 0; background: none; text-align: left; }
    .similar-site strong { font-weight: 600; }
    button.similar-site:hover { background: var(--pale); box-shadow: -8px 0 0 var(--pale), 8px 0 0 var(--pale); }
    .checks .checks-note { padding-top: 12px; border-top: 1px solid var(--line); color: var(--muted); }

    .surroundings-heading { margin-bottom: 8px; font-weight: 700; }
    .bars { display: grid; gap: 6px; }
    .bar-row { display: grid; grid-template-columns: 76px minmax(0, 1fr) 44px; gap: 12px; align-items: center; }
    .bar { height: 8px; border-radius: 4px; background: var(--line); }
    .bar span { display: block; height: 8px; border-radius: 4px; background: var(--blue); }
    .bar-row span:last-child { text-align: right; font-weight: 700; }
    .shopping-context { margin-top: 10px; }

    .page { max-width: 1600px; padding: 36px 32px 56px; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 20px 0 4px; font-size: 18px; }
    .controls .field { font-weight: 700; }
    .rule-details { margin-bottom: 26px; color: var(--muted); }
    .rule-details summary { display: inline-block; min-height: 32px; padding-top: 6px; color: var(--blue); cursor: pointer; text-decoration: underline; text-underline-offset: 3px; }
    .rule-details p { max-width: 75ch; }
    .candidate-table { width: 100%; border-collapse: separate; border-spacing: 0; text-align: left; }
    .candidate-table th, .candidate-table td { padding: 14px 20px 12px 0; border-bottom: 1px solid var(--line); vertical-align: middle; }
    .candidate-table thead th { padding: 0 20px 8px 0; border-bottom: 2px solid var(--ink); color: var(--muted); font-size: 15px; font-weight: 600; vertical-align: bottom; }
    .candidate-table .number { text-align: right; }
    .candidate-table tbody .number { font-size: 22px; font-weight: 800; }
    .candidate-table .last-shortlisted > * { border-bottom: 3px solid var(--blue); }
    .candidate-row { cursor: pointer; }
    @media (min-width: 861px) { .candidate-row:hover > * { background: var(--paler); } }
    .site-button { max-width: 100%; padding: 6px 0 3px; border: 0; border-radius: 4px; background: none; text-align: left; font-size: 17px; font-weight: 700; overflow-wrap: anywhere; }
    .candidate-row.selected .site-button { padding: 6px 12px 3px; background: var(--blue); color: #ffffff; }
    .candidate-row.not-shortlisted { color: var(--muted); }
    .axis { position: relative; height: 20px; font-size: 13px; }
    .axis span { position: absolute; transform: translateX(-50%); }
    .range { position: relative; height: 22px; }
    .range span { position: absolute; }
    .range-line { left: 0; right: 0; top: 10px; height: 1px; background: var(--line); }
    .range-bar { top: 8px; height: 6px; border-radius: 3px; background: var(--interval); }
    .range-dot { top: 4px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%; background: var(--blue); }
    .not-shortlisted .range-bar { background: #c3cbd8; }
    .not-shortlisted .range-dot { background: var(--border); }
    .table-footer { display: flex; flex-wrap: wrap; align-items: center; gap: 0 24px; padding-top: 8px; }
    .table-footer p { flex: 1 1 280px; color: var(--muted); }
    .comparison-empty { padding: 28px; border-radius: 6px; background: var(--pale); }
    .comparison-empty p { margin: 6px 0 18px; max-width: 60ch; }
    .selected-strip { margin-top: 20px; padding: 24px 24px 14px; border-radius: 6px; background: var(--pale); }
    .strip-columns { display: flex; flex-wrap: wrap; gap: 22px 56px; }
    .strip-main { flex: 1 1 320px; display: grid; gap: 6px; align-content: start; }
    .strip-main p { max-width: 56ch; }
    .strip-main .button-row { margin-top: 10px; align-items: center; }
    .strip-surroundings { flex: 1 1 320px; }
    .share-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
    .share-grid strong { display: block; font-size: 22px; font-weight: 800; }
    .selected-strip .checks { margin-top: 12px; }
    .selected-strip .checks li { border-color: var(--line); }
    .screening-boundary { margin-top: 20px; max-width: 80ch; color: var(--muted); }

    .model-page { display: grid; grid-template-columns: minmax(0, 560px) minmax(0, 1fr); gap: 40px 72px; max-width: 1400px; }
    .model-page .lead { margin: 14px 0 28px; font-size: 18px; max-width: 58ch; }
    .hero-numbers { display: grid; grid-template-columns: 1fr 1fr; gap: 24px 40px; margin-bottom: 38px; }
    .hero-numbers strong { display: block; margin-bottom: 8px; font-size: 60px; line-height: 1; font-weight: 800; }
    .chat-table { width: 100%; margin: 14px 0 28px; border-collapse: collapse; text-align: left; }
    .chat-table th, .chat-table td { padding: 11px 16px 9px 0; border-bottom: 1px solid var(--line); }
    .chat-table thead th { border-bottom: 2px solid var(--ink); color: var(--muted); font-size: 15px; font-weight: 600; }
    .chat-table td, .chat-table thead th + th { padding-right: 0; text-align: right; }
    .chat-table td:last-child { font-weight: 800; }
    .report-links { margin: 0; padding: 0; list-style: none; font-weight: 700; }
    .report-links a { display: inline-block; padding: 6px 0; }
    .model-figure { position: relative; margin: 0; }
    .model-figure figcaption p { margin: 6px 0 14px; max-width: 62ch; }
    #accuracyChart svg { display: block; width: 100%; max-width: 720px; font-family: inherit; }
    #accuracyChart .point { cursor: pointer; }
    #accuracyChart .point:hover circle:last-child { stroke: var(--ink); }
    .chart-tip { position: absolute; z-index: 2; max-width: 260px; padding: 9px 13px 6px; border-radius: 6px; background: var(--ink); color: #ffffff; font-size: 14px; pointer-events: none; }

    .contextual-agent { position: fixed; z-index: 1200; top: 0; right: 0; bottom: 0; width: var(--ask-width); display: flex; flex-direction: column; border-left: 1px solid var(--line); background: var(--paler); transform: translateX(100%); visibility: hidden; transition: transform .22s ease, visibility 0s .22s; }
    body.ask-open .contextual-agent { transform: none; visibility: visible; transition: transform .22s ease; }
    .ask-heading { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; padding: 24px 20px 16px 28px; }
    .ask-heading h2 { margin-bottom: 4px; font-size: 20px; }
    .icon-button { flex: none; display: grid; place-items: center; width: 44px; height: 44px; margin-top: -8px; border: 0; border-radius: 6px; background: none; }
    .icon-button:hover { background: var(--pale); }
    .answer { flex: 1; min-height: 0; overflow-y: auto; padding: 4px 28px 16px; }
    .turn { display: grid; gap: 10px; margin-bottom: 20px; }
    .turn-question { justify-self: end; max-width: 85%; padding: 10px 14px 7px; border-radius: 6px; background: var(--blue); color: #ffffff; overflow-wrap: anywhere; }
    .turn-answer { padding: 14px 16px 12px; border: 1px solid var(--line); border-radius: 6px; background: #ffffff; overflow-wrap: anywhere; }
    .turn-answer > * + * { margin-top: 8px; }
    .turn-answer ul, .turn-answer ol { margin-bottom: 0; padding-left: 20px; }
    .turn-answer li + li { margin-top: 4px; }
    .turn-note { color: var(--muted); font-size: 14px; }
    .ask-composer { display: grid; gap: 10px; min-width: 0; padding: 12px 28px 16px; border-top: 1px solid var(--line); }
    .suggestions { display: flex; flex-wrap: wrap; gap: 8px; }
    .suggestion { min-height: 44px; padding: 7px 14px 4px; border: 1px solid var(--border); border-radius: 6px; background: #ffffff; font-size: 15px; line-height: 1.3; text-align: left; }
    .suggestion:hover:not(:disabled) { border-color: var(--blue); background: var(--pale); }
    .has-turns .suggestions { flex-wrap: nowrap; margin-right: -28px; padding: 3px 28px 3px 3px; margin-left: -3px; overflow-x: auto; scrollbar-width: none; }
    .has-turns .suggestion { flex: none; }
    .agent-input-row { display: flex; gap: 8px; }
    .agent-input-row textarea { flex: 1; min-width: 0; padding: 10px 12px; resize: none; }

    @media (min-width: 1180px) {
      .page-shell { transition: padding-right .22s ease; }
      body.ask-open .page-shell { padding-right: var(--ask-width); }
      body.ask-open #workspace-explore.active { grid-template-columns: minmax(420px, 1fr) minmax(0, 1fr); }
      body.ask-open .model-page { grid-template-columns: minmax(0, 1fr); }
    }
    @media (max-width: 1080px) {
      .model-page { grid-template-columns: minmax(0, 720px); }
    }
    @media (max-width: 860px) {
      h1 { font-size: 30px; }
      .app-header { position: static; flex-wrap: wrap; gap: 0 12px; padding: 8px 16px 0; }
      .app-name { flex: 1; min-width: 0; font-size: 18px; line-height: 1.2; }
      .ask-open-button { flex: none; padding-inline: 18px; }
      .workspace-tabs { order: 3; flex: 1 0 100%; gap: 22px; }
      .workspace-tab { min-height: 44px; }
      #workspace-explore.active { grid-template-columns: minmax(0, 1fr); grid-template-rows: none; grid-template-areas: 'intro' 'map' 'result'; }
      .explore-intro { padding: 24px 16px 18px; }
      .explore-map { position: relative; top: auto; height: 340px; min-height: 0; }
      .explore-result { padding: 0 16px 36px; }
      .result-card { border-top: 0; }
      .page { padding: 24px 16px 40px; }
      .estimate strong { font-size: 64px; }
      .candidate-table, .candidate-table tbody { display: block; }
      .candidate-table thead { display: none; }
      .candidate-table tr { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 4px 16px; padding: 12px 0; border-bottom: 1px solid var(--line); }
      .candidate-table tr.last-shortlisted { border-bottom: 3px solid var(--blue); }
      .candidate-table tr > *, .candidate-table .last-shortlisted > * { padding: 0; border: 0; }
      .candidate-table .range-cell, .candidate-table .evidence-cell { grid-column: 1 / -1; }
      .range-text { position: static; width: auto; height: auto; clip-path: none; color: var(--muted); font-size: 14px; }
      .candidate-table tbody { border-top: 2px solid var(--ink); }
      .selected-strip { margin-inline: -16px; border-radius: 0; padding: 22px 16px 12px; }
      .contextual-agent { width: 100%; border-left: 0; }
      .ask-heading { padding: 18px 8px 12px 16px; }
      .answer { padding-inline: 16px; }
      .ask-composer { padding: 10px 16px 14px; }
      .has-turns .suggestions { margin-right: -16px; padding-right: 16px; }
      .chart-tip { max-width: 220px; }
    }
    @media (max-width: 480px) {
      .location-form { grid-template-columns: minmax(0, 1fr); }
      .form-hint { margin-top: -4px; }
      .controls { font-size: 16px; gap: 8px; }
      .hero-numbers { gap: 20px; }
      .chat-table thead th { font-size: 14px; }
      .chat-table th, .chat-table td { padding-right: 0; }
      .chat-table td, .chat-table thead th + th { padding-left: 14px; }
      .hero-numbers strong { font-size: 48px; }
      .map-legend { right: 8px; top: 8px; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { transition: none !important; }
    }
  </style>
</head>
<body>
  <div class="page-shell" id="pageShell">
  <header class="app-header">
    <div class="app-name">Amsterdam Footfall Estimator</div>
    <nav class="workspace-tabs" aria-label="Pages">
      <button class="workspace-tab" type="button" data-workspace="explore" aria-current="page">Explore</button>
      <button class="workspace-tab" type="button" data-workspace="shortlist">Shortlist</button>
      <button class="workspace-tab" type="button" data-workspace="methodology">How good is the model?</button>
    </nav>
    <button class="ask-open-button" id="askOpenBtn" type="button" aria-expanded="false" aria-controls="askPanel">Ask</button>
  </header>

  <main>
    <section id="workspace-explore" class="workspace active" data-workspace-panel="explore">
      <div class="explore-intro">
        <h1>How many people pass this spot in a week?</h1>
        <p class="lead">Location intelligence for outdoor advertising. Pick any point in Amsterdam: a model trained on 25 street sensors estimates its weekly footfall, so you know which advertising sites to check first.</p>
        <form class="location-form" id="locationForm" novalidate>
          <label>Latitude, longitude<input class="field" id="coordInput" autocomplete="off" inputmode="text" spellcheck="false"></label>
          <label>Name for this spot<input class="field" id="candidateName" autocomplete="off" spellcheck="false" maxlength="80"></label>
          <button class="button" id="evaluateBtn" type="submit">Estimate footfall</button>
          <p class="form-hint">Or click the map.</p>
        </form>
        <p id="inputMessage" class="explore-message" role="alert"></p>
      </div>
      <div class="explore-map">
        <div id="map" aria-label="Map of Amsterdam with the sensor sites and the selected point"></div>
        <div class="map-legend">
          <div><svg aria-hidden="true" width="18" height="18" viewBox="0 0 18 18"><circle cx="9" cy="9" r="6" fill="#12408f"/></svg>Street sensor, larger means busier</div>
          <div><svg aria-hidden="true" width="18" height="18" viewBox="0 0 28 38"><path d="M14 1C6.8 1 1 6.8 1 14c0 9.5 13 23 13 23s13-13.5 13-23C27 6.8 21.2 1 14 1z" fill="#e07a1f"/></svg>Selected point</div>
        </div>
      </div>
      <div class="explore-result">
        <section id="candidateResult" class="result-card" aria-label="Estimate"></section>
        <div class="result-actions button-row">
          <button class="button" id="saveCandidateBtn" type="button">Add to shortlist</button>
          <button class="button quiet" id="askWhyBtn" type="button">Ask why it scores this</button>
        </div>
        <div id="exploreMessage" class="explore-message" aria-live="polite"></div>
      </div>
    </section>

    <section id="workspace-shortlist" class="workspace page" data-workspace-panel="shortlist">
      <h1>Which sites deserve a field visit first?</h1>
      <div class="controls">
        <label for="shortlistSize">Show the top</label>
        <select class="field" id="shortlistSize"><option>1</option><option>2</option><option selected>3</option><option>4</option><option>5</option><option>6</option><option>7</option><option>8</option></select>
        <label for="campaignObjective">for</label>
        <select class="field" id="campaignObjective">
          <option value="exposure">maximum weekly exposure</option>
          <option value="tourism">tourism awareness</option>
          <option value="retail">retail and high streets</option>
          <option value="transit">commuters and transit</option>
        </select>
        <label for="evidencePolicy">with</label>
        <select class="field" id="evidencePolicy">
          <option value="balanced">balanced</option>
          <option value="strict">strict</option>
          <option value="exploratory">exploratory</option>
        </select>
        <span>evidence</span>
      </div>
      <details class="rule-details"><summary>What these choices filter out</summary><p id="campaignRule"></p></details>

      <table class="candidate-table" hidden>
        <colgroup><col style="width:32%"><col style="width:14%"><col style="width:32%"><col style="width:22%"></colgroup>
        <thead><tr>
          <th scope="col">Location</th>
          <th scope="col" class="number">Weekly passers</th>
          <th scope="col">80% interval, same scale for every row<div class="axis" id="intervalAxis" aria-hidden="true"></div></th>
          <th scope="col">Evidence</th>
        </tr></thead>
        <tbody id="savedCandidates"></tbody>
      </table>
      <div class="table-footer" id="tableFooter" hidden>
        <p id="candidateWorkspaceNote"></p>
        <button class="link-button" id="addAnotherCandidateBtn" type="button">Add another site</button>
        <button class="link-button" id="clearCandidatesBtn" type="button">Clear all</button>
      </div>
      <div id="comparisonEmpty" class="comparison-empty">
        <h2>Nothing to compare yet</h2>
        <p>Add sites from Explore, or start with five sensor sites that run from the busiest to the quietest.</p>
        <div class="button-row">
          <button class="button" id="emptySampleCandidatesBtn" type="button">Load five example sites</button>
          <button class="button quiet" id="openExploreBtn" type="button">Pick a spot on the map</button>
        </div>
      </div>

      <section class="selected-strip" id="selectedStrip" aria-label="Selected location" hidden></section>
      <p class="screening-boundary">A shortlist sets the order for field checks. It is not buying advice: price, availability and screen visibility are not in the data, and the example sites are sensor locations, not screens for sale.</p>
    </section>

    <section id="workspace-methodology" class="workspace" data-workspace-panel="methodology">
      <div class="page model-page">
        <div>
          <h1>Good at the order of sites, rough on the exact count</h1>
          <p class="lead">Each of the 25 sensor sites was predicted by a model that had never seen it. Use the result to decide where to count first, not to replace the count.</p>
          <div class="hero-numbers">
            <div><strong id="rankScore"></strong><p>rank correlation. A score of 1 would put every site in the right order.</p></div>
            <div><strong id="typicalMiss"></strong><p>typical miss. Half the sites were off by less, half by more.</p></div>
          </div>
          <h2>The chat was tested too</h2>
          <p>Correct replies to questions held back during development.</p>
          <table class="chat-table">
            <thead><tr><th scope="col">Where</th><th scope="col">Questions</th><th scope="col">Tool chosen by rules</th><th scope="col">Tool chosen by Claude</th></tr></thead>
            <tbody>
              <tr><th scope="row">Dashboard</th><td>58</td><td>24</td><td>55</td></tr>
              <tr><th scope="row">Command line</th><td>54</td><td>39</td><td>53</td></tr>
            </tbody>
          </table>
          <ul class="report-links">
            <li><a href="https://github.com/Shaoxuan-Shi/ai-location-intelligence-ads/blob/main/docs/results_summary.md">Full model results</a></li>
            <li><a href="https://github.com/Shaoxuan-Shi/ai-location-intelligence-ads/blob/main/outputs/tables/site_predictions_weekly.csv">All 25 sensor sites, row by row</a></li>
            <li><a href="https://github.com/Shaoxuan-Shi/ai-location-intelligence-ads/blob/main/docs/assistant_evaluation.md">How the chat was tested</a></li>
            <li><a href="https://github.com/Shaoxuan-Shi/ai-location-intelligence-ads">Source code</a></li>
          </ul>
        </div>
        <figure class="model-figure">
          <figcaption>
            <h2>Where it misses</h2>
            <p>Predicted people a week, going up, against the real count, going across. Orange marks four clear misses. <span id="sensorPeriod"></span></p>
          </figcaption>
          <div id="accuracyChart"></div>
          <div class="chart-tip" id="chartTip" hidden></div>
        </figure>
      </div>
    </section>
  </main>
  </div>

  <aside class="contextual-agent" id="askPanel" aria-label="Ask" inert>
    <div class="ask-heading">
      <div><h2>Ask about locations or the model</h2><p class="muted">Compare sites, build a shortlist, or ask how the estimates are made.</p></div>
      <button class="icon-button" id="askCloseBtn" type="button" aria-label="Close Ask"><svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M4 4l12 12M16 4L4 16"/></svg></button>
    </div>
    <div id="answer" class="answer" role="log" aria-live="polite" aria-label="Questions and answers" tabindex="0"></div>
    <div class="ask-composer">
      <p class="small muted">"This location" means <strong id="askSubject"></strong>.</p>
      <div id="suggestions" class="suggestions" role="group" aria-label="Example questions"></div>
      <div id="turnstileBox"></div>
      <label class="sr-only" for="askInput">Your question</label>
      <div class="agent-input-row"><textarea class="field" id="askInput" rows="2" placeholder="Why weekly and not hourly footfall?"></textarea><button class="button" id="askBtn" type="button">Ask</button></div>
      <p class="small muted" id="assistantNote" hidden>Questions go to Anthropic's Claude. Leave out personal information.</p>
    </div>
  </aside>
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
    let exploreRow = null;
    let activePage = 'explore';
    let customMarker = null;
    let selectedCandidateKey = null;
    let savedCandidates = [];
    let lastAgentRun = null;
    const repoUrl = 'https://github.com/Shaoxuan-Shi/ai-location-intelligence-ads/blob/main/';
    const candidateStorageKey = 'amsterdam-location-agent-v2-candidates';

    const mapElement = document.getElementById('map');
    function showMapNotice(message, target = mapElement) {
      const notice = document.createElement('div');
      notice.className = 'comparison-empty';
      notice.textContent = message;
      target.appendChild(notice);
    }
    // Without the street map, draw the city from the shops, venues, stops and sights in the model data.
    function addPoiBackdrop(targetMap) {
      const Backdrop = L.GridLayer.extend({
        createTile(coords) {
          const size = this.getTileSize();
          const tile = document.createElement('canvas');
          const scale = window.devicePixelRatio || 1;
          tile.width = size.x * scale;
          tile.height = size.y * scale;
          const pen = tile.getContext('2d');
          pen.scale(scale, scale);
          pen.fillStyle = '#93a5c4';
          const origin = coords.scaleBy(size);
          const radius = Math.max(0.8, Math.min(2.4, (coords.z - 10) * 0.45));
          for (const point of pois) {
            const at = targetMap.project([point[0], point[1]], coords.z).subtract(origin);
            if (at.x < -3 || at.y < -3 || at.x > size.x + 3 || at.y > size.y + 3) continue;
            pen.beginPath();
            pen.arc(at.x, at.y, radius, 0, 2 * Math.PI);
            pen.fill();
          }
          return tile;
        }
      });
      new Backdrop({attribution: 'Dots: shops, venues, stops and sights from <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a>'}).addTo(targetMap);
    }
    function supportsWebGL() {
      try {
        const canvas = document.createElement('canvas');
        return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'));
      } catch (error) {
        return false;
      }
    }
    function addBasemap(targetMap) {
      if (typeof L.maplibreGL !== 'function' || !supportsWebGL()) {
        addPoiBackdrop(targetMap);
        return;
      }
      try {
        const basemap = L.maplibreGL({style: 'https://tiles.openfreemap.org/styles/positron'}).addTo(targetMap);
        const glMap = basemap.getMaplibreMap();
        let styleLoaded = false;
        glMap.once('style.load', () => { styleLoaded = true; });
        glMap.on('error', () => {
          if (styleLoaded || !targetMap.hasLayer(basemap)) return;
          targetMap.removeLayer(basemap);
          addPoiBackdrop(targetMap);
        });
      } catch (error) {
        addPoiBackdrop(targetMap);
      }
    }
    let map = null;
    if (typeof L === 'object') {
      map = L.map('map').setView([52.3745, 4.8985], 14);
      addBasemap(map);
    } else {
      showMapNotice('The map could not load. Type a coordinate instead: the estimate, the shortlist and Ask still work.');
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
    function activateWorkspace(name) {
      const changed = name !== activePage;
      activePage = name;
      document.querySelectorAll('.workspace-tab').forEach(tab => {
        if (tab.dataset.workspace === name) tab.setAttribute('aria-current', 'page');
        else tab.removeAttribute('aria-current');
      });
      document.querySelectorAll('[data-workspace-panel]').forEach(panel => {
        panel.classList.toggle('active', panel.dataset.workspacePanel === name);
      });
      if (name === 'explore' && exploreRow) current = exploreRow;
      if (name === 'shortlist') {
        const selected = savedCandidates.find(item => candidateKey(item) === selectedCandidateKey);
        if (selected) updateShortlistDetail(selected);
      }
      if (current) renderSuggestions(current);
      if (changed) window.scrollTo(0, 0);
      requestAnimationFrame(() => { if (name === 'explore' && map) map.invalidateSize(); });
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
      return `<div class="bar-row"><span>${labelText}</span><div class="bar"><span style="width:${Math.max(0, Math.min(100, value))}%"></span></div><span>${Math.round(value)}%</span></div>`;
    }
    function sensorAt(lat, lon) {
      return anchors.find(anchor => hav(lat, lon, anchor.lat, anchor.lon) <= 15) || null;
    }
    // Closest official shopping area within the radius, measured to its outline points.
    function nearbyShoppingArea(lat, lon, radius) {
      let best = {name: '', distance: radius};
      for (const area of ctx.shoppingAreas) {
        const polygons = area.geometry?.type === 'Polygon' ? [area.geometry.coordinates] : area.geometry?.coordinates || [];
        for (const [outline] of polygons) {
          for (const [x, y] of outline) {
            const distance = hav(lat, lon, y, x);
            if (distance < best.distance) best = {name: area.name, distance};
          }
        }
      }
      return best;
    }
    // Names a point after its surroundings, so several clicked points stay distinguishable in the shortlist and the chat.
    function defaultLocationName(lat, lon) {
      const sensor = sensorAt(lat, lon);
      if (sensor) return sensor.name;
      const area = shoppingArea(lat, lon).name;
      const street = nearbyShoppingArea(lat, lon, 600);
      const anchor = nearbyAnchorExposure(lat, lon);
      const nearest = anchor.nearestDistance < street.distance ? anchor.nearestName : street.name;
      const base = area || (nearest ? `Near ${nearest.replace(/ \(.*\)$/, '')}` : `Point ${lat.toFixed(4)}, ${lon.toFixed(4)}`);
      const key = candidateKey({lat, lon});
      const taken = new Set(savedCandidates.filter(item => candidateKey(item) !== key).map(item => item.name));
      let name = base;
      for (let number = 2; taken.has(name); number += 1) name = `${base} (${number})`;
      return name;
    }
    const passIcon = '<svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24"><circle cx="12" cy="12" r="11" fill="#12408f"/><path d="M7 12.5l3.4 3.4L17 9" fill="none" stroke="#ffffff" stroke-width="2.5"/></svg>';
    const cautionIcon = '<svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24"><path d="M12 1.5L23.5 22H.5z" fill="#e07a1f"/><path d="M12 9v6M12 17.5v2" stroke="#14213a" stroke-width="2.5"/></svg>';
    // The four checks behind the reliability label. Thresholds live in reliabilityFlagDetails.
    function reliabilityChecks(row) {
      const flags = new Set(reliabilityFlags(row));
      const closest = row.comparables[0]?.featureDistance;
      const outside = outOfRangeFeatures(row);
      return [
        {
          question: 'Is there a similar sensor site?',
          caution: flags.has('limited training coverage'),
          answer: caution => caution ? 'none matches closely' : `${row.supportCount} of ${anchors.length} match${row.supportCount === 1 ? 'es' : ''} closely`,
          detail: `Closest match: feature distance ${closest === undefined ? 'unknown' : closest.toFixed(2)}. A typical match is ${ctx.featureSupport.typicalThreshold.toFixed(2)} or less.`
        },
        {
          question: 'How far off was the model at similar sites?',
          caution: flags.has('model error at similar sites'),
          answer: () => `${Math.round(row.comparableError * 100)}% on average`,
          detail: 'Average miss at the three most similar sites, each predicted unseen. Caution starts above 75%.'
        },
        {
          question: 'Is footfall steady from week to week?',
          caution: flags.has('historical variability'),
          answer: () => `similar sites vary by ${Math.round(row.variability * 100)}%`,
          detail: 'Spread of the middle half of past weeks, as a share of a typical week. Caution starts above 45%.'
        },
        {
          question: 'Has the model seen values like these?',
          caution: flags.has('inputs outside the training range'),
          answer: caution => caution ? `${row.outsideFeatureCount} of ${model.features.length} inputs are out of range` : `all ${model.features.length} inputs are in range`,
          detail: outside.length
            ? outside.map(item => `${item.label}: ${Math.round(item.value)}, sensors cover ${Math.round(item.min)} to ${Math.round(item.max)}`).join('. ') + '.'
            : 'Shops, venues, stops, sights and the other inputs.'
        }
      ];
    }
    function reliabilityHtml(row, linkToMap = false) {
      const level = reliabilityLevel(row);
      const checks = reliabilityChecks(row);
      const cautions = checks.filter(check => check.caution).length;
      const result = cautions ? `${cautions} of ${checks.length} checks raise${cautions === 1 ? 's' : ''} a caution` : `all ${checks.length} checks pass`;
      const sites = row.comparables.map(item => {
        const text = `<strong>${escapeHtml(item.name)}</strong><span>${fmt(item.actual)} a week, ${Math.round(item.geoDistance) < 15 ? 'this spot' : `${fmt(item.geoDistance)} m away`}</span>`;
        return `<li>${linkToMap ? `<button type="button" class="similar-site" data-sensor="${escapeHtml(item.name)}">${text}</button>` : `<div class="similar-site">${text}</div>`}</li>`;
      }).join('');
      return `<details class="checks">
          <summary><span class="${cautions ? 'caution-text' : ''}">${level.label} reliability: ${result}</span><span class="toggle-label"></span></summary>
          <ul class="check-list">${checks.map(check => `<li>${check.caution ? cautionIcon : passIcon}<div><strong>${check.question}</strong><div>${check.caution ? 'Caution' : 'Pass'}: ${check.answer(check.caution)}</div><div class="small">${escapeHtml(check.detail)}</div></div></li>`).join('')}</ul>
          <h3 class="similar-heading">Most similar sensor sites</h3>
          <ul class="similar-sites">${sites}</ul>
          <p class="checks-note small">"Likely" means an approximate 80% interval. Passing all checks supports screening. It does not guarantee the number.</p>
        </details>`;
    }
    const surroundings = [['Retail', 'retailPct'], ['Horeca', 'horecaPct'], ['Transit', 'transitPct'], ['Tourism', 'tourismPct']];
    function shoppingContext(row) {
      return row.shoppingArea ? `Inside the official shopping area ${row.shoppingArea}.` : 'Outside the official shopping areas.';
    }
    function renderResult(result) {
      const sensor = sensorAt(result.lat, result.lon);
      const card = document.getElementById('candidateResult');
      const wasOpen = card.querySelector('.checks')?.open;
      card.innerHTML = `
        <h2 class="plaque">${escapeHtml(result.name)}</h2>
        <p class="estimate"><strong>${compactFmt(result.predicted)}</strong><span>people a week, likely ${compactFmt(result.low)} to ${compactFmt(result.high)}</span></p>
        ${sensor ? `<p class="sensor-note">A street sensor stands here. It counted ${compactFmt(sensor.actual)} in a typical week.</p>` : ''}
        ${reliabilityHtml(result, true)}
        <p class="surroundings-heading">Busier surroundings than this share of sensor sites</p>
        <div class="bars">${surroundings.map(([label, key]) => bar(label, result[key])).join('')}</div>
        <p class="shopping-context muted">${escapeHtml(shoppingContext(result))}</p>
      `;
      if (wasOpen) card.querySelector('.checks').open = true;
      card.querySelectorAll('[data-sensor]').forEach(button => {
        const marker = () => sensorMarkers.get(button.dataset.sensor);
        const highlight = on => marker()?.setStyle(on ? {color: '#e07a1f', weight: 5} : sensorStyle);
        button.addEventListener('mouseenter', () => { highlight(true); marker()?.bringToFront(); });
        button.addEventListener('mouseleave', () => highlight(false));
        button.addEventListener('focus', () => highlight(true));
        button.addEventListener('blur', () => highlight(false));
        button.addEventListener('click', () => {
          if (!marker()) return;
          if (narrowScreen.matches) mapElement.scrollIntoView({block: 'center'});
          map.panTo(marker().getLatLng());
          marker().openPopup();
        });
      });
    }
    const narrowScreen = window.matchMedia('(max-width: 860px)');
    const sensorStyle = {color: '#ffffff', weight: 1.5};
    const sensorMarkers = new Map();
    function placeCustomMarker(result) {
      if (!map || typeof L !== 'object') return;
      if (customMarker) customMarker.remove();
      const icon = L.divIcon({
        className: '',
        html: '<svg width="34" height="46" viewBox="0 0 28 38"><path d="M14 1C6.8 1 1 6.8 1 14c0 9.5 13 23 13 23s13-13.5 13-23C27 6.8 21.2 1 14 1z" fill="#e07a1f" stroke="#14213a" stroke-width="1.5"/><circle cx="14" cy="14" r="4.5" fill="#ffffff"/></svg>',
        iconSize: [34, 46],
        iconAnchor: [17, 45],
        popupAnchor: [0, -42]
      });
      customMarker = L.marker([result.lat, result.lon], {icon, alt: `Selected point: ${result.name}`, zIndexOffset: 1000}).addTo(map);
      customMarker.bindPopup(`<strong>${escapeHtml(result.name)}</strong><br>${compactFmt(result.predicted)} people a week, likely ${compactFmt(result.low)} to ${compactFmt(result.high)}`);
      if (!map.getBounds().pad(-0.05).contains([result.lat, result.lon])) map.panTo([result.lat, result.lon]);
    }
    function isSupportedCoordinate(lat, lon) {
      return Number.isFinite(lat) && Number.isFinite(lon) && lat >= 52.30 && lat <= 52.43 && lon >= 4.75 && lon <= 5.05;
    }
    function parseCoordinateInput(text) {
      const numbers = (String(text).match(/-?\d+(?:\.\d+)?/g) || []).map(Number);
      return {lat: numbers[0], lon: numbers[1]};
    }
    // The form, the result and the map marker always describe the same point.
    function showInExplore(result) {
      current = result;
      exploreRow = result;
      document.getElementById('coordInput').value = `${Number(result.lat).toFixed(6)}, ${Number(result.lon).toFixed(6)}`;
      document.getElementById('candidateName').value = result.name;
      document.getElementById('inputMessage').textContent = '';
      document.getElementById('exploreMessage').textContent = '';
      renderResult(result);
      placeCustomMarker(result);
      renderSuggestions(result);
    }
    function evaluateAt(lat, lon, name = '') {
      showInExplore(evaluate(lat, lon, name || defaultLocationName(lat, lon)));
    }
    function runEvaluation() {
      const {lat, lon} = parseCoordinateInput(document.getElementById('coordInput').value);
      if (!isSupportedCoordinate(lat, lon)) {
        document.getElementById('inputMessage').textContent = 'Enter latitude and longitude inside Amsterdam, for example 52.3726, 4.8921. Latitude runs from 52.30 to 52.43 and longitude from 4.75 to 5.05.';
        return;
      }
      const typed = document.getElementById('candidateName').value.trim();
      const moved = exploreRow && candidateKey(exploreRow) !== candidateKey({lat, lon});
      evaluateAt(lat, lon, moved && typed === exploreRow.name ? '' : typed);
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
          label: 'model error at similar sites',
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
          ? 'No sensor site is within the typical feature-match threshold'
          : `${row.supportCount} sensor site${row.supportCount === 1 ? '' : 's'} fall within the typical feature-match threshold`;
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
        if (Array.isArray(restored)) savedCandidates = restored.slice(0, candidateLimit);
      } catch (error) {
        savedCandidates = [];
      }
    }
    function evidenceSummary(row) {
      const flags = reliabilityFlagDetails(row);
      return flags.length ? `${flags.length} caution${flags.length === 1 ? '' : 's'}` : 'no cautions';
    }
    // One log scale for every row, so intervals can be compared by eye.
    const intervalScale = {min: 3000, max: 2_000_000};
    function intervalPosition(value) {
      const share = Math.log10(Math.max(value, 1) / intervalScale.min) / Math.log10(intervalScale.max / intervalScale.min);
      return Math.round(1000 * Math.max(0, Math.min(1, share))) / 10;
    }
    function intervalHtml(row) {
      const left = intervalPosition(row.low);
      return `<div class="range" aria-hidden="true"><span class="range-line"></span><span class="range-bar" style="left:${left}%;width:${Math.max(0, intervalPosition(row.high) - left)}%"></span><span class="range-dot" style="left:${intervalPosition(row.predicted)}%"></span></div><span class="sr-only range-text">Likely ${compactFmt(row.low)} to ${compactFmt(row.high)}</span>`;
    }
    function candidateStatus(row) {
      const key = candidateKey(row);
      const run = lastAgentRun;
      const place = run.ranked.findIndex(item => candidateKey(item) === key);
      if (place >= 0 && place < run.selected.length) {
        return {label: 'shortlisted', reason: run.ranked.length === 1 ? 'The only site that passes the current filters.' : `Number ${place + 1} of ${run.ranked.length} sites that pass the current filters, by weekly passers.`};
      }
      if (place >= 0) return {label: 'below the cut', reason: `Passes the filters, but ranks ${place + 1} and you asked for the top ${run.brief.shortlistSize}.`};
      const excluded = run.excluded.find(item => candidateKey(item.candidate) === key);
      return {label: 'filtered out', reason: `Filtered out: ${(excluded?.reasons || ['it does not meet the current criteria']).join('; ')}.`};
    }
    function updateShortlistDetail(row) {
      if (!row || !lastAgentRun) return;
      const strip = document.getElementById('selectedStrip');
      const sameRow = selectedCandidateKey === candidateKey(row);
      const wasOpen = sameRow && strip.querySelector('.checks')?.open;
      selectedCandidateKey = candidateKey(row);
      if (activePage === 'shortlist') current = candidateSnapshot(row);
      strip.hidden = false;
      strip.innerHTML = `
        <div class="strip-columns">
          <div class="strip-main">
            <h2>${escapeHtml(row.name)}</h2>
            <p>${fmt(row.predicted)} people a week, likely ${compactFmt(row.low)} to ${compactFmt(row.high)}.</p>
            <p>${escapeHtml(candidateStatus(row).reason)}</p>
            <div class="button-row"><button class="button" type="button" data-action="map">See on the map</button><button class="button quiet" type="button" data-action="remove">Remove</button></div>
          </div>
          <div class="strip-surroundings">
            <p class="surroundings-heading">Busier surroundings than this share of sensor sites</p>
            <div class="share-grid">${surroundings.map(([label, key]) => `<div><strong>${Math.round(row[key])}%</strong>${label}</div>`).join('')}</div>
            <p class="shopping-context muted">${escapeHtml(shoppingContext(row))}</p>
          </div>
        </div>
        ${reliabilityHtml(row)}`;
      if (wasOpen) strip.querySelector('.checks').open = true;
      strip.querySelector('[data-action="map"]').addEventListener('click', () => {
        showInExplore(candidateSnapshot(row));
        activateWorkspace('explore');
      });
      strip.querySelector('[data-action="remove"]').addEventListener('click', () => {
        savedCandidates = savedCandidates.filter(item => candidateKey(item) !== candidateKey(row));
        selectedCandidateKey = null;
        persistCandidates();
        renderCandidateWorkspace();
        document.querySelector('#savedCandidates .selected .site-button, #emptySampleCandidatesBtn')?.focus();
      });
      document.querySelectorAll('#savedCandidates .candidate-row').forEach(element => {
        const isSelected = element.dataset.key === selectedCandidateKey;
        element.classList.toggle('selected', isSelected);
        element.querySelector('.site-button').setAttribute('aria-pressed', String(isSelected));
      });
      if (current) renderSuggestions(current);
    }
    function clearShortlistDetail() {
      selectedCandidateKey = null;
      if (exploreRow) current = exploreRow;
      document.getElementById('selectedStrip').hidden = true;
      document.getElementById('selectedStrip').innerHTML = '';
    }
    function renderCandidateWorkspace() {
      const body = document.getElementById('savedCandidates');
      const hasCandidates = savedCandidates.length > 0;
      document.querySelector('.candidate-table').hidden = !hasCandidates;
      document.getElementById('tableFooter').hidden = !hasCandidates;
      document.getElementById('comparisonEmpty').hidden = hasCandidates;
      if (!hasCandidates) {
        lastAgentRun = null;
        body.innerHTML = '';
        clearShortlistDetail();
        if (current) renderSuggestions(current);
        return;
      }
      lastAgentRun = buildShortlist(campaignBrief());
      const {ranked, selected, excluded} = lastAgentRun;
      const ordered = [...ranked, ...rankCandidates(excluded.map(item => item.candidate))];
      if (!ordered.some(item => candidateKey(item) === selectedCandidateKey)) selectedCandidateKey = candidateKey(ordered[0]);
      const belowCut = ranked.length - selected.length;
      document.getElementById('candidateWorkspaceNote').textContent = [
        `${ordered.length} site${ordered.length === 1 ? '' : 's'} compared: ${selected.length} shortlisted`,
        belowCut ? `${belowCut} below the cut` : '',
        excluded.length ? `${excluded.length} filtered out` : ''
      ].filter(Boolean).join(', ') + '.';
      body.innerHTML = ordered.map((row, index) => {
        const shortlisted = index < selected.length;
        const reliability = reliabilityLevel(row);
        const classes = ['candidate-row', shortlisted ? '' : 'not-shortlisted', index === selected.length - 1 ? 'last-shortlisted' : ''].filter(Boolean).join(' ');
        return `
        <tr class="${classes}" data-key="${candidateKey(row)}">
          <th scope="row"><button type="button" class="site-button">${escapeHtml(row.name)}</button></th>
          <td class="number">${compactFmt(row.predicted)}</td>
          <td class="range-cell">${intervalHtml(row)}</td>
          <td class="evidence-cell${shortlisted && reliability.className !== 'strong' ? ' caution-text' : ''}">${reliability.label}, ${candidateStatus(row).label}</td>
        </tr>`;
      }).join('');
      body.querySelectorAll('.candidate-row').forEach(element => {
        element.addEventListener('click', () => {
          const candidate = savedCandidates.find(item => candidateKey(item) === element.dataset.key);
          if (candidate) updateShortlistDetail(candidate);
        });
      });
      updateShortlistDetail(savedCandidates.find(item => candidateKey(item) === selectedCandidateKey));
    }
    const candidateLimit = 12;
    function saveCurrentCandidate() {
      if (!current) runEvaluation();
      const key = candidateKey(current);
      const existing = savedCandidates.findIndex(item => candidateKey(item) === key);
      if (existing < 0 && savedCandidates.length >= candidateLimit) {
        return `The shortlist holds ${candidateLimit} sites at most. Remove one before adding ${current.name}.`;
      }
      if (existing >= 0) savedCandidates[existing] = candidateSnapshot(current);
      else savedCandidates.push(candidateSnapshot(current));
      persistCandidates();
      renderCandidateWorkspace();
      const count = `${savedCandidates.length} site${savedCandidates.length === 1 ? '' : 's'}`;
      return existing >= 0 ? `${current.name} is already on the list of ${count}.` : `Added ${current.name}. You are comparing ${count}.`;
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
        else if (savedCandidates.length < candidateLimit) savedCandidates.push(candidateSnapshot(candidate));
      }
      lastAgentRun = null;
      if (selected) current = selected;
      persistCandidates();
      renderCandidateWorkspace();
      return `Loaded ${unique.length} sensor sites as examples, from the busiest to the quietest.`;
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
        ? 'Maximum weekly exposure filters nothing on surroundings; sites are ranked by weekly passers.'
        : `For ${objectiveLabels[brief.objective]}, a site needs busier surroundings of that kind than 60% of sensor sites. The rest are ranked by weekly passers.`;
      const evidenceRule = brief.evidencePolicy === 'strict'
        ? 'Strict evidence keeps only sites where all four reliability checks pass.'
        : brief.evidencePolicy === 'balanced'
          ? 'Balanced evidence filters out a site when more than one input is outside the values the model has seen, when the model missed similar sites by more than 150%, or when its mix of surroundings is unlike any sensor site.'
          : 'Exploratory evidence filters nothing out, but cautions stay visible.';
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
      const level = reliabilityLevel(row).label.toLowerCase();
      const questions = [
        `Why is this location's reliability ${level}?`,
        savedCandidates.length >= 2 ? 'Compare my top two candidates' : 'Rank 52.3731, 4.8926 and 52.3717, 4.8989',
        'How accurate is the model?'
      ];
      document.getElementById('askSubject').textContent = row.name;
      const container = document.getElementById('suggestions');
      container.innerHTML = '';
      questions.forEach(question => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'suggestion';
        button.textContent = question;
        button.disabled = askBusy;
        button.addEventListener('click', () => ask(question));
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
        `The estimate sits ${position} of the counted traffic, above about ${Math.round(exposurePct)}% of sensor sites.`,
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
          `Similar sensor sites averaged ${Math.round(row.comparableError * 100)}% held-out error when each was tested as unseen.`,
          `Similar sites' middle 50% of historical weeks span ${Math.round(row.variability * 100)}% of their median; lower is more stable.`,
          `${row.outsideFeatureCount} of ${model.features.length} inputs are outside their observed training range, and the feature combination is ${coverageText(row.jointSimilarityPct)}.`
        ],
        flags.length ? 'Validate pedestrian flow and screen visibility before committing media budget.' : 'Use the estimate for shortlisting, then validate visibility and pedestrian flow before purchase.'
      );
    }
    function answerCautions(sections, row) {
      const flags = reliabilityFlagDetails(row);
      const evidence = flags.length
        ? flags.map(item => `${item.label.charAt(0).toUpperCase() + item.label.slice(1)}: ${item.detail}`)
        : ['Error at similar sites, historical variability, single-input training range, and feature-combination coverage are all within their caution thresholds.'];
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
      if (flags.includes('historical variability')) checks.push('Repeat the check on more than one day because similar sensor sites show elevated week-to-week variability.');
      if (flags.includes('inputs outside the training range') || flags.includes('limited training coverage')) checks.push('Document the local context carefully because this feature combination has limited support among the sensor sites.');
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
        outside.length ? 'Treat the estimate as extrapolation and inspect the out-of-range inputs before shortlisting.' : 'Use training coverage and the error at similar sites alongside this check.'
      );
    }
    function answerComparables(sections, row) {
      const closest = row.comparables[0];
      const delta = closest?.actual ? 100 * (row.predicted - closest.actual) / closest.actual : 0;
      addSection(
        sections,
        'Similar sensor sites',
        `${closest?.name || 'No sensor site'} is the closest match in the model's feature space, not necessarily the closest point on the map.`,
        [
          ...row.comparables.map(item => `${item.name}: feature distance ${item.featureDistance.toFixed(2)}, ${Math.round(item.geoDistance)}m away, observed median ${fmt(item.actual)} weekly passers.`),
          `The nearest sensor on the map is ${row.nearestAnchorName}, about ${Math.round(row.nearestAnchorDistance)}m away.`,
          closest ? `This candidate's estimate is ${Math.abs(Math.round(delta))}% ${delta >= 0 ? 'above' : 'below'} the closest feature match's observed median.` : ''
        ].filter(Boolean),
        'Compare local street direction, entrances, visibility, and pedestrian routing before treating a sensor site as operationally equivalent.'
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
          `Estimated exposure is above about ${Math.round(exposurePct)}% of sensor sites.`,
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
        ['The model estimates typical weekly pedestrian exposure from historical sensor counts and location context only.'],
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
          return {trace: ['answer_from_docs'], message: 'The project documentation does not answer this clearly, so I will not guess. These pages come closest, or ask about the selected location.', sources: ['methodology.md', 'model_card.md', 'results_summary.md'].map(file => sourceLink(`${file} › `)), sourcesLead: 'See'};
        }
        return {trace: ['answer_from_docs'], message: doc.answer, sources: (doc.citations || []).map(item => sourceLink(item.label))};
      }
      if (step.tool === 'show_data_boundary') {
        const labels = (step.args?.fields || []).map(field => boundaryLabels[field] || field);
        return {
          trace: ['show_data_boundary'],
          message: `The current data cannot determine ${labels.join(', ')}. The model estimates typical weekly pedestrian exposure from historical sensor counts and location context only. Use an inventory, audience, or field-audit source for this decision.`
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
          message: `By predicted weekly exposure, ${leader.name} leads with ${fmt(leader.predicted)} weekly passers, ${leadPct}% above ${runnerUp.name} at ${fmt(runnerUp.predicted)}. ${leader.name} has ${evidenceSummary(leader)}; ${runnerUp.name} has ${evidenceSummary(runnerUp)}. Check the intervals and the filters on the Shortlist page before treating this as a fieldwork priority.`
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
          message: `Good at the order, rough on the count. Predicting ${anchors.length} sensor sites it had never seen, the model reached a rank correlation of ${validationMetric('loocv_rank_correlation')} and missed the count by ${validationMetric('median_held_out_percentage_error')} at the typical site.\n\nAll validation figures:\n${lines.join('\n')}\n\nThe model is useful for relative screening and ranking but is not precise enough to replace fieldwork. Ask about a selected location for its own interval and evidence.`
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
    const documentTitles = {
      'README.md': 'README', 'architecture.md': 'Architecture', 'methodology.md': 'Methodology', 'model_card.md': 'Model card',
      'results_summary.md': 'Results', 'self_review.md': 'Self-review', 'assistant_evaluation.md': 'Chat evaluation'
    };
    // Citation labels look like "methodology.md › Why Weekly Passers"; GitHub anchors are the lower-case heading with hyphens.
    function sourceLink(label) {
      const [file, heading = ''] = String(label).split(' › ');
      const anchor = heading.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').trim().replace(/\s/g, '-');
      const title = documentTitles[file] || file;
      return {
        label: heading ? `${title}, ${heading}` : title,
        url: `${repoUrl}${file === 'README.md' ? '' : 'docs/'}${file}${anchor ? `#${anchor}` : ''}`
      };
    }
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
            setAnswerStatus('Complete the check below to use Claude, or wait and the built-in rules will answer.');
          },
          'after-interactive-callback': () => {
            if (turnstileWaiter) setAnswerStatus('Thinking…');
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
    let askBusy = false;
    let pendingAnswer = null;
    function openAsk() {
      document.body.classList.add('ask-open');
      document.getElementById('askPanel').inert = false;
      document.getElementById('pageShell').inert = narrowScreen.matches;
      document.getElementById('askOpenBtn').setAttribute('aria-expanded', 'true');
      resizeMapAfterPanel();
    }
    function closeAsk() {
      document.body.classList.remove('ask-open');
      document.getElementById('pageShell').inert = false;
      document.getElementById('askOpenBtn').setAttribute('aria-expanded', 'false');
      document.getElementById('askOpenBtn').focus();
      document.getElementById('askPanel').inert = true;
      resizeMapAfterPanel();
    }
    function resizeMapAfterPanel() {
      setTimeout(() => { if (map && activePage === 'explore') map.invalidateSize(); }, 260);
    }
    function ask(question) {
      document.getElementById('askInput').value = question;
      openAsk();
      return runAgent();
    }
    function startTurn(question) {
      const turn = document.createElement('div');
      turn.className = 'turn';
      turn.innerHTML = `<p class="turn-question">${escapeHtml(question)}</p><div class="turn-answer"><p>Thinking…</p></div>`;
      const log = document.getElementById('answer');
      log.appendChild(turn);
      document.getElementById('askPanel').classList.add('has-turns');
      log.scrollTop = log.scrollHeight;
      return turn.querySelector('.turn-answer');
    }
    function setAnswerStatus(text) {
      if (pendingAnswer) pendingAnswer.innerHTML = `<p>${escapeHtml(text)}</p>`;
    }
    // Tool replies are plain text with "- " and "1. " lines; show them as paragraphs and lists.
    function answerHtml(text) {
      const inline = value => escapeHtml(value).replace(/^([A-Z][A-Za-z -]{2,28}): (?=\S)/, '<strong>$1.</strong> ');
      return String(text).split(/\n{2,}/).map(block => {
        const parts = [];
        for (const line of block.split('\n').filter(Boolean)) {
          const tag = /^- /.test(line) ? 'ul' : /^\d+\. /.test(line) ? 'ol' : 'p';
          const last = parts[parts.length - 1];
          if (tag === 'p') parts.push({tag, items: [inline(line)]});
          else {
            const item = `<li>${escapeHtml(line.replace(/^(?:-|\d+\.) /, ''))}</li>`;
            if (last?.tag === tag) last.items.push(item);
            else parts.push({tag, items: [item]});
          }
        }
        return parts.map(part => `<${part.tag}>${part.items.join('')}</${part.tag}>`).join('');
      }).join('');
    }
    function finishTurn(target, {trace, messages, sources, sourcesLead, routedBy, fallbackReason}) {
      const isDocAnswer = trace.includes('answer_from_docs');
      const isBoundary = trace.includes('show_data_boundary') || trace.includes('show_agent_scope');
      const links = sources.map(item => `<a href="${escapeHtml(item.url)}" target="_blank" rel="noopener">${escapeHtml(item.label)}</a>`).join('; ');
      const reason = fallbackNotes[fallbackReason] ? ` because ${fallbackNotes[fallbackReason]}` : '';
      const note = isDocAnswer
        ? `${sourcesLead || 'Answered by Claude from the project documentation:'} ${links}`
        : `${isBoundary ? '' : 'Calculated by the dashboard. '}Tool chosen by ${routedBy === 'Claude' ? 'Claude' : `the built-in rules${reason}`}.`;
      target.innerHTML = `${messages.map(answerHtml).join('')}<p class="turn-note">${note}</p>`;
      const changesShortlist = ['compare_saved_candidates', 'generate_shortlist', 'save_candidates', 'save_current_candidate', 'read_candidate_status'].some(name => trace.includes(name));
      if (changesShortlist && savedCandidates.length && activePage !== 'shortlist') {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'link-button';
        button.textContent = 'Open the shortlist';
        button.addEventListener('click', () => {
          activateWorkspace('shortlist');
          if (narrowScreen.matches) closeAsk();
        });
        target.appendChild(button);
      }
      const log = document.getElementById('answer');
      log.scrollTop += target.closest('.turn').getBoundingClientRect().top - log.getBoundingClientRect().top - 4;
    }
    function setAskBusy(busy) {
      askBusy = busy;
      document.querySelectorAll('#askBtn, .suggestion').forEach(button => { button.disabled = busy; });
    }
    async function runAgent() {
      if (askBusy) return null;
      if (!current) runEvaluation();
      const input = document.getElementById('askInput');
      const question = input.value.trim();
      if (!question) {
        input.focus();
        return null;
      }
      input.value = '';
      setAskBusy(true);
      const target = startTurn(question);
      pendingAnswer = target;
      const trace = ['plan_request'];
      const messages = [];
      const sources = [];
      let plan = null;
      let sourcesLead = '';
      let routedBy = 'rules';
      let fallbackReason = '';
      try {
        if (assistantEnabled) {
          try {
            plan = planFromChoice(await askWorker(question), question);
            routedBy = 'Claude';
          } catch (error) {
            fallbackReason = error.message;
          }
        }
        if (!plan) plan = planAgentRequest(question);
        for (const step of plan) {
          const result = executeAgentTool(step);
          trace.push(...result.trace);
          if (result.message) messages.push(result.message);
          sources.push(...(result.sources || []));
          sourcesLead = result.sourcesLead || sourcesLead;
        }
        finishTurn(target, {trace, messages, sources, sourcesLead, routedBy, fallbackReason});
      } catch (error) {
        setAnswerStatus('This question could not be answered. Rephrase it, or pick one of the examples below.');
        throw error;
      } finally {
        pendingAnswer = null;
        setAskBusy(false);
        if (current) renderSuggestions(current);
      }
      return {plan, trace, messages, routedBy};
    }
    function validationMetric(name) {
      return ctx.validationSummary.find(row => row.metric === name)?.value ?? '';
    }
    function longDate(value) {
      return new Date(`${String(value).slice(0, 10)}T12:00:00Z`).toLocaleDateString('en-GB', {day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC'});
    }
    const chartLabels = {
      'Kalverstraat t.h.v. 1': {text: ['Kalverstraat'], dx: -13, dy: -6, align: 'end'},
      'Damstraat': {text: ['Damstraat, too low'], dx: 4, dy: 30, narrowDy: 25, align: 'middle', miss: true},
      'Bloedstraat': {text: ['Bloedstraat, too high'], dx: -12, dy: -8, align: 'end', miss: true},
      'Zeeburg': {text: ['Zeeburg,', 'too high'], dx: -7, dy: -32, narrowDy: -12, align: 'start', miss: true},
      'Pontsteiger N (ri. NDSM)': {text: ['Pontsteiger N, too low'], dx: 13, dy: 16, align: 'start', miss: true}
    };
    function renderModelPage() {
      document.getElementById('rankScore').textContent = Number(validationMetric('loocv_rank_correlation')).toFixed(2);
      document.getElementById('typicalMiss').textContent = `${Math.round(parseFloat(validationMetric('median_held_out_percentage_error')))}%`;
      document.getElementById('sensorPeriod').textContent = `Counts run from ${longDate(ctx.audit.first_week)} to ${longDate(ctx.audit.last_week)}.`;
      renderAccuracyChart();
      narrowScreen.addEventListener('change', renderAccuracyChart);
    }
    function renderAccuracyChart() {
      const narrow = narrowScreen.matches;
      const size = narrow ? 290 : 480;
      const margin = narrow ? 40 : 56;
      const small = narrow ? 13 : 14;
      const dotRadius = narrow ? 5.5 : 7;
      const at = value => size * Math.log10(value / 3000) / Math.log10(1e6 / 3000);
      const ticks = [[1e4, '10k'], [1e5, '100k'], [1e6, '1m']].map(([value, label]) => {
        const p = at(value).toFixed(1);
        return `<path d="M${p} 0V${size}M0 ${size - p}H${size}" stroke="#c9d3e1" fill="none"/><text x="${p}" y="${size + 22}" text-anchor="middle" font-size="${small}" fill="#51607a">${label}</text><text x="-8" y="${size - p + 5}" text-anchor="end" font-size="${small}" fill="#51607a">${label}</text>`;
      }).join('');
      const points = anchors.map((anchor, index) => {
        const x = at(anchor.actual), y = size - at(anchor.looPredicted);
        const label = chartLabels[anchor.name];
        return `<g class="point" data-index="${index}"><circle cx="${x}" cy="${y}" r="15" fill="transparent"/><circle cx="${x}" cy="${y}" r="${dotRadius}" fill="${label?.miss ? '#e07a1f' : '#12408f'}" stroke="#ffffff" stroke-width="2"/></g>`
          + (label ? `<text y="${y + (narrow ? label.narrowDy ?? label.dy : label.dy)}" text-anchor="${label.align}" font-size="${small + 1}" font-weight="700" fill="#14213a" pointer-events="none">${(narrow ? [label.text[0].split(',')[0]] : label.text).map((line, row) => `<tspan x="${x + label.dx}" dy="${row ? 18 : 0}">${line}</tspan>`).join('')}</text>` : '');
      }).join('');
      const chart = document.getElementById('accuracyChart');
      chart.innerHTML = `<svg role="img" aria-label="Scatter chart of counted against predicted weekly passers for ${anchors.length} sensor sites. Most lie near the diagonal. Zeeburg and Bloedstraat are predicted too high, Damstraat and Pontsteiger N too low." viewBox="${-margin} -24 ${size + margin + (narrow ? 20 : 64)} ${size + 80}">${ticks}<path d="M0 ${size}L${size} 0" stroke="#14213a" stroke-width="1.5"/><text x="${size * 0.44}" y="${size * 0.53}" font-size="${small}" fill="#14213a" transform="rotate(-45 ${size * 0.44} ${size * 0.53})">exactly right</text>${points}<text x="${size / 2}" y="${size + 50}" text-anchor="middle" font-size="${small + 1}" fill="#14213a">Counted by the sensor, people a week</text></svg>`;
      const tip = document.getElementById('chartTip');
      const figure = chart.closest('figure');
      chart.querySelectorAll('.point').forEach(point => {
        const anchor = anchors[Number(point.dataset.index)];
        point.addEventListener('pointerenter', () => {
          tip.innerHTML = `<strong>${escapeHtml(anchor.name)}</strong><br>Counted ${fmt(anchor.actual)}<br>Predicted unseen ${fmt(anchor.looPredicted)}<br>Off by ${Math.round(anchor.looPctError * 100)}%`;
          tip.hidden = false;
          const dot = point.lastElementChild.getBoundingClientRect();
          const box = figure.getBoundingClientRect();
          const left = Math.min(dot.right - box.left + 8, box.width - tip.offsetWidth);
          tip.style.left = `${Math.max(0, left)}px`;
          tip.style.top = `${dot.top - box.top - tip.offsetHeight - 6}px`;
        });
        point.addEventListener('pointerleave', () => { tip.hidden = true; });
        point.addEventListener('click', () => {
          tip.hidden = true;
          evaluateAt(anchor.lat, anchor.lon, anchor.name);
          activateWorkspace('explore');
        });
      });
    }
    if (map && typeof L === 'object') {
      anchors.forEach(anchor => {
        const marker = L.circleMarker([anchor.lat, anchor.lon], {
          ...sensorStyle,
          radius: Math.max(5, Math.min(18, Math.sqrt(anchor.actual) / 42)),
          fillColor: '#12408f',
          fillOpacity: 0.82
        }).addTo(map);
        marker.bindPopup(`<strong>${escapeHtml(anchor.name)}</strong><br>Counted ${fmt(anchor.actual)} people in a typical week.<br>The model, not having seen this site, predicted ${fmt(anchor.looPredicted)}.<br><button type="button" class="link-button" data-anchor="${escapeHtml(anchor.name)}">Show the estimate here</button>`);
        sensorMarkers.set(anchor.name, marker);
      });
      map.on('popupopen', event => {
        const button = event.popup.getElement()?.querySelector('[data-anchor]');
        const anchor = button && anchors.find(item => item.name === button.dataset.anchor);
        if (!anchor) return;
        button.onclick = () => {
          map.closePopup();
          evaluateAt(anchor.lat, anchor.lon, anchor.name);
        };
      });
      map.on('click', event => {
        const {lat, lng} = event.latlng;
        if (!isSupportedCoordinate(lat, lng)) {
          document.getElementById('inputMessage').textContent = 'That point is outside the area the model covers. Pick a point inside Amsterdam.';
          return;
        }
        evaluateAt(Number(lat.toFixed(6)), Number(lng.toFixed(6)));
        if (narrowScreen.matches) customMarker.openPopup();
      });
    }
    document.querySelectorAll('.workspace-tab').forEach(tab => {
      tab.addEventListener('click', () => activateWorkspace(tab.dataset.workspace));
    });
    document.getElementById('locationForm').addEventListener('submit', event => {
      event.preventDefault();
      runEvaluation();
    });
    document.getElementById('saveCandidateBtn').addEventListener('click', () => {
      const box = document.getElementById('exploreMessage');
      box.textContent = saveCurrentCandidate();
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'link-button';
      button.textContent = 'Open the shortlist';
      button.addEventListener('click', () => activateWorkspace('shortlist'));
      box.appendChild(button);
    });
    document.getElementById('emptySampleCandidatesBtn').addEventListener('click', () => {
      loadSampleCandidates();
      document.querySelector('#savedCandidates .site-button')?.focus({preventScroll: true});
    });
    document.getElementById('clearCandidatesBtn').addEventListener('click', () => {
      savedCandidates = [];
      persistCandidates();
      renderCandidateWorkspace();
      document.getElementById('emptySampleCandidatesBtn').focus();
    });
    document.getElementById('openExploreBtn').addEventListener('click', () => activateWorkspace('explore'));
    document.getElementById('addAnotherCandidateBtn').addEventListener('click', () => activateWorkspace('explore'));
    ['campaignObjective', 'evidencePolicy', 'shortlistSize'].forEach(id => {
      document.getElementById(id).addEventListener('change', () => {
        renderCampaignRule();
        renderCandidateWorkspace();
      });
    });
    document.getElementById('intervalAxis').innerHTML = [[1e4, '10k'], [1e5, '100k'], [1e6, '1m']].map(([value, label]) => `<span style="left:${intervalPosition(value)}%">${label}</span>`).join('');
    document.getElementById('askOpenBtn').addEventListener('click', () => {
      if (document.body.classList.contains('ask-open')) {
        closeAsk();
        return;
      }
      openAsk();
      document.getElementById('askInput').focus({preventScroll: true});
    });
    document.getElementById('askCloseBtn').addEventListener('click', closeAsk);
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && document.body.classList.contains('ask-open')) closeAsk();
    });
    document.getElementById('askWhyBtn').addEventListener('click', () => ask('Which factors drive the estimate for this location?'));
    document.getElementById('askBtn').addEventListener('click', runAgent);
    document.getElementById('askInput').addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        runAgent();
      }
    });
    restoreCandidates();
    const start = anchors.find(item => item.name.includes('Kalverstraat')) || anchors[0];
    evaluateAt(start.lat, start.lon, start.name);
    renderCampaignRule();
    renderCandidateWorkspace();
    renderModelPage();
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
