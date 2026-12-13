# Architecture

The repository keeps modeling, product rules, and presentation separate so that campaign preferences cannot silently change the traffic estimate.

```mermaid
flowchart LR
    sources["Amsterdam Open Data and OpenStreetMap"] --> fetch["Fetch and cache"]
    fetch --> features["Location feature pipeline"]
    features --> experiments["Target and feature experiments"]
    experiments --> model["Huber-Ridge model artifact"]
    model --> bundle["Versioned runtime bundle"]
    bundle --> evaluator["Deterministic candidate evaluator"]
    evaluator --> evidence["Prediction and reliability evidence"]
    evidence --> rules["Campaign eligibility rules"]
    rules --> dashboard["Static shortlist dashboard"]
    rules --> cli["JSON CLI"]
    cli --> skill["ZAP location-intelligence skill"]
```

## Runtime boundary

The published dashboard remains a static application. Model coefficients, compact location features, validation evidence, and shortlist rules are bundled into the generated HTML. The same generated context is also written to `outputs/runtime/runtime_bundle.json`, allowing the Python runtime, CLI, and skill to evaluate locations without the excluded 198 MB raw-data cache. A live model server is not required. Internet access is used only for map libraries and basemap tiles.

The browser and Python implementations are checked against golden coordinates and shortlist fixtures in CI. This cross-runtime contract prevents the static dashboard and agent-facing tools from silently diverging.

## Main components

| Component | Responsibility |
| --- | --- |
| `src/fetch_data.py` | Download and cache public source data |
| `src/build_features.py` | Build reproducible location features |
| `src/target_model_experiments.py` | Audit targets and robust-model variants |
| `src/feature_experiments.py` | Compare candidate feature sets |
| `src/model_weekly_passers.py` | Train, validate, and serialize the selected model |
| `src/evaluate_location.py` | Apply the same feature and model logic to a new coordinate |
| `src/runtime_engine.py` | Evaluate a coordinate from the compact versioned runtime bundle |
| `src/shortlist.py` | Apply shared campaign eligibility and exposure-ranking rules |
| `src/agent_cli.py` | Expose deterministic evaluation and shortlisting as structured JSON |
| `src/generate_dashboard.py` | Generate the self-contained product dashboard |
| `.agents/skills/zap-location-intelligence/` | Teach an agent when and how to invoke the deterministic tools |

## Decision boundary

The model estimates typical weekly pedestrian exposure. Campaign objectives are applied afterward as transparent eligibility filters. Screen visibility, price, availability, audience demographics, and ROI remain external inputs that require operational data or field validation.

## Bounded agent

The V2 agent supports one job: turn a saved set of Amsterdam outdoor-advertising candidate locations into an evidence-based shortlist.

It cannot modify model predictions, access unregistered data, or make final media-buying decisions.

### Workflow

1. Evaluate a candidate from coordinates or a map click.
2. Save candidates to the browser workspace.
3. Read a campaign brief from the controls or a natural-language request.
4. Apply transparent campaign-context and evidence filters.
5. Rank eligible candidates by predicted typical weekly passers.
6. Return a ranked shortlist and explicit exclusion reasons.

### Registered tools

- `save_current_candidate`
- `load_sample_candidates`
- `clear_candidate_workspace`
- `compare_saved_candidates`
- `set_campaign_brief`
- `build_shortlist`
- `explain_candidate_status`
- `explain_exclusions`
- `explain_current_location`

The deterministic planner maps a user request to one or more of these tools. A request such as "Build a strict tourism shortlist of three sites" updates the brief, applies the filters, ranks eligible candidates, and returns the shortlist in sequence.

Questions can refer to a saved candidate by name. If the name is missing or ambiguous, the agent returns a boundary message instead of silently answering for another location. Caution-signal questions use a separate intent from model-driver questions.

### Filter first, rank second

Campaign preferences leave the footfall model and its coefficients unchanged.

- Maximum exposure applies no contextual filter.
- Tourism, retail, and transit objectives require the corresponding context percentile to be at least 60.
- Strict evidence requires zero out-of-range inputs, comparable-anchor error no greater than 75%, historical spread no greater than 45%, joint similarity of at least 25%, and at least one typical feature match.
- Balanced evidence allows at most one out-of-range input, comparable-anchor error no greater than 150%, and joint similarity of at least 10%.
- Exploratory evidence does not exclude candidates; caution signals remain visible.

Eligible candidates are then ranked only by the existing predicted typical weekly passers, so business preferences never enter the traffic estimate and no weighted score is needed.

### State and auditability

The browser stores up to 12 candidate evaluations locally. The user interface shows only decision-relevant predictions, campaign fit, reliability evidence, status, and exclusion reasons. Internal execution steps are available to tests but are not presented as a user-facing feature.

### Data boundaries

The agent cannot determine:

- media price or CPM
- inventory availability
- audience demographics
- screen orientation or visibility
- campaign ROI
- hourly, daily, or live traffic

Those outputs require additional data sources and cannot be inferred from the current weekly Crowdmonitor model.

### Future language-model planner

A language model may later replace the deterministic intent parser for more flexible phrasing and clarification questions. It should receive only the registered tool schemas and structured tool outputs. All numerical claims must remain grounded in deterministic tools, with user confirmation before any external or irreversible action.

The repository skill follows this boundary today: it calls `src/agent_cli.py --json`, treats the returned structure as the sole source for numerical claims, and does not copy model or shortlist logic into its instructions.
