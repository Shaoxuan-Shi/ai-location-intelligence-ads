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
- `explain_model_validation`
- `rank_coordinates`: ranks up to 12 typed coordinates without saving them

The deterministic planner maps a user request to one or more of these tools. A request such as "Build a strict tourism shortlist of three sites" updates the brief, applies the filters, ranks eligible candidates, and returns the shortlist in sequence.

Questions can refer to a saved candidate by name. If the name is missing or ambiguous, the agent returns a boundary message instead of silently answering for another location. Caution-signal questions use a separate intent from model-driver questions.

### Filter first, rank second

Campaign preferences leave the footfall model and its coefficients unchanged.

- Maximum exposure applies no contextual filter.
- Tourism, retail, and transit objectives require the corresponding context percentile to be at least 60.
- Strict evidence requires zero out-of-range inputs, comparable-anchor error no greater than 75%, historical spread no greater than 45%, a feature combination within training coverage, and at least one typical feature match.
- Balanced evidence allows at most one out-of-range input, comparable-anchor error no greater than 150%, and a feature combination that is not outside training coverage.
- Training coverage compares the distance, in standardised feature space, from a candidate to its nearest training anchor with the training anchors' distances to their own nearest neighbours. It is reported as within training coverage (at or below the 75th percentile of those neighbour distances), at the edge, or outside (above the 90th percentile).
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

### CLI routing order

`src/agent_cli.py` has two routers. The default regular-expression router works without an API key and routes each request in a fixed order; only its last step can call a language model:

1. Unsupported decisions (price, CPM, ROI, inventory, buying, live or hourly traffic, demographics, screen visibility) return `unsupported_decision` with the documentation sections that explain the limit, chosen by BM25 without a model call.
2. Two or more coordinates return `candidate_ranking`: up to 12 points are evaluated, filtered by the brief in the request, ordered by predicted weekly passers, and grouped into tiers. A new tier starts only when the higher estimate lies above the next candidate's prediction interval, so candidates within a tier cannot be told apart. One coordinate returns `location_evaluation`.
3. A named training anchor returns `location_evaluation`; a name that matches several anchors returns `ambiguous_reference` with the candidates instead of picking one.
4. Model-level accuracy questions return `model_validation` from the bundled leave-one-anchor-out summary.
5. Shortlist, ranking, and exclusion requests return `campaign_shortlist`.
6. Anything else goes to documentation question answering. A grounded answer returns `doc_answer`; otherwise the request returns `out_of_scope`. Before this change, unrecognised requests fell through to a default shortlist.

### Documentation answers

`src/doc_qa.py` answers method and limitation questions from README and `docs/`, split into 61 sections labelled by file and heading. Claude Haiku receives either all sections (`full`, the default) or the three highest BM25 sections (`rag`), with the same instructions in both modes so they can be compared. The answer must cite section labels. A citation that was not in the prompt is dropped, and any number that does not appear in a cited section withholds the whole answer. The model never sees location features, coefficients, or shortlist rules as inputs to compute from, so it cannot produce an estimate.

The API key is read from `ANTHROPIC_API_KEY` in the user's shell. Without it, or when the API fails, the CLI returns `out_of_scope` with a pointer to the documents; tests and `make eval` never call the API.

### Language-model router

With `--router llm` (or `ZAP_ROUTER=llm`), `src/llm_router.py` asks Claude Haiku to choose one of eight tools: evaluate a coordinate, rank coordinates, evaluate a named anchor, build a shortlist, report model validation, answer from the documentation, decline an unsupported request, or mark the request out of scope. The model returns only the tool name and categorical arguments (objective, evidence policy, shortlist size, anchor name, refusal categories), each checked against a fixed list. Coordinates are read from the request text and anchor names are matched by the same code as the regular-expression router, so a name that fits several anchors still returns `ambiguous_reference`. The reply carries a `router` field naming the tool and arguments. Without an API key, or when the reply cannot be parsed or the chosen tool cannot run, the regular-expression router answers and `router.mode` is `regex_fallback`.

### Dashboard assistant service

The dashboard is a static page, so its chat box reaches the model through a Cloudflare Worker (`worker/`) that holds the API key. For each question the Worker asks Claude Haiku to choose one of 13 browser tools (the dashboard's tools plus answer from the documentation, decline, and out of scope) and, for documentation questions, returns a full-context answer only if it passes the same citation and number checks as the CLI. The browser then runs the chosen tool, so every estimate, ranking and shortlist is still computed in the page.

Before any model call the Worker checks the request's origin, a 500-character limit, a Turnstile bot check, 5 questions per IP per minute and 200 per day for the whole site; the Anthropic workspace has a monthly spend limit. Questions are not stored. On any refusal or error the chat box uses its rule-based planner, and the reply says which planner chose the tool. The chat box stays rule-based until `worker/public_config.json` names the Worker and the Turnstile site key.

The repository skill follows this boundary today: it calls `src/agent_cli.py --json`, treats the returned structure as the sole source for numerical claims, and does not copy model or shortlist logic into its instructions.
