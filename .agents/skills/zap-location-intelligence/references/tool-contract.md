# Deterministic tool contract

## Runtime source

`outputs/runtime/runtime_bundle.json` contains the compact POIs, shopping areas, anchor evidence, model coefficients, thresholds, schema version, model version, and data-as-of date required for offline evaluation. It is generated from the same context used by the static Dashboard.

Use `src/runtime_engine.py` for location evaluation and `src/shortlist.py` for campaign filtering and ranking. `src/agent_cli.py` is the stable command-line adapter for skills and other agents.

## Supported requests

### Rank a list of coordinates

```bash
python3 src/agent_cli.py --json "Rank 52.3731 4.8922, 52.3780 4.9000 and 52.3600 4.8850 for retail with strict evidence"
```

Two or more coordinates return `kind=candidate_ranking`: `ranked` (each with `rank`, `tier`, and the candidate fields), `excluded` (with `reasons`), `outside_supported_area`, and `truncated` beyond 12 points. Candidates sharing a `tier` cannot be told apart; report them as a group, not as a strict order. The ranking is for screening, not a media-buying decision.

### Evaluate a coordinate

```bash
python3 src/agent_cli.py --json "Estimate 52.3731 4.8922"
```

The response has `kind=location_evaluation` and a `candidate` object containing:

- `predicted_weekly_passers`
- `prediction_low` and `prediction_high`
- `interval_coverage`, `interval_method`, and `interval_width_ratio`
- retail, horeca, transit, and tourism percentiles
- similar-anchor error and historical spread
- training-range and feature-support evidence
- comparable anchors
- runtime version and data date
- per-policy pass/fail reasons, freshness warning, and field-validation priorities

### Build a shortlist

```bash
python3 src/agent_cli.py --json "Build a strict tourism top 3 shortlist"
```

The response has `kind=campaign_shortlist`, `decision_status=screening_only`, a normalized `brief`, ordered `field_validation_candidates`, candidate-universe metadata, counts, and explicit exclusion reasons. The current built-in universe is historical training anchors, not live ZAP inventory.

### Handle unsupported decisions

CPM, ROI, price, inventory, buying approval, live/hourly traffic, demographics, and screen-visibility requests return `kind=unsupported_decision`. Report `unsupported_fields`, `missing_inputs`, and `allowed_next_steps`, and point to the documentation listed in `sources` (each with `label` and `excerpt`). Do not add a prediction or shortlist to that response.

### Handle ambiguous location names

A name shared by several training anchors, such as "Oudezijds Voorburgwal", returns `kind=ambiguous_reference` with `matching_anchors`. Ask the user which one they mean and call again with the full name; do not pick one.

### Report model-level validation

```bash
python3 src/agent_cli.py --json "What is the model's overall error?"
```

The response has `kind=model_validation`, `anchor_count`, and `metrics` (the bundled leave-one-anchor-out summary with `metric`, `value`, `detail`). Quote these values; they describe the model, not a specific location.

### Answer documentation questions

Questions about method, features, experiments, or limits return `kind=doc_answer` when `ANTHROPIC_API_KEY` is set: `answer`, `citations` (section `label` and `excerpt`), `mode` (`full` or `rag`), `model`, and `grounding`. Repeat the answer with its citations; do not add numbers that are not in it. The answer is drawn from documentation only and is never a location estimate.

### Handle out-of-scope requests

Requests no tool handles, and documentation questions that cannot be answered with grounding, return `kind=out_of_scope` with `supported_requests` and `documentation`. `doc_qa.reason` explains why no documentation answer was given: `no_api_key`, `api_error`, `not_in_docs`, or `ungrounded`. Do not substitute a shortlist or estimate.

### Router choice

`--router regex` (default) uses fixed keyword rules. `--router llm` lets Claude Haiku choose the tool; the reply then carries `router` with `mode` (`llm` or `regex_fallback`), `tool`, and `args`. The response kinds and fields above are the same under both routers, and every number still comes from the deterministic tools.

## Selection rules

- `exposure`: no contextual eligibility filter.
- `tourism`, `retail`, or `transit`: matching context percentile must be at least 60.
- `strict`: zero out-of-range inputs, similar-anchor error at most 75%, historical spread at most 45%, `training_coverage` of `within`, and at least one typical feature match.
- `balanced`: at most one out-of-range input, similar-anchor error at most 150%, and `training_coverage` not `outside`.
- `exploratory`: do not exclude on evidence; keep cautions visible.
- Rank eligible candidates only by predicted typical weekly passers.

## Unsupported decisions

Return the limitation and the missing input when asked for media price, CPM, inventory availability, audience demographics, screen direction or visibility, campaign ROI, hourly traffic, or live traffic. Recommend field validation or an appropriate operational data source; do not calculate a substitute.
