# Amsterdam Footfall Estimator

_Evidence-based site screening and campaign shortlisting for outdoor advertising in Amsterdam._

> **Portfolio case study:** This repository documents the design, implementation, validation, and engineering decisions behind an end-to-end location-intelligence product.

### [Launch the interactive dashboard →](https://shaoxuan-shi.github.io/ai-location-intelligence-ads/)

### Explore and evaluate a candidate location

![Explore page: an estimate of 498k people a week at Kalverstraat with its likely range, reliability result, and surroundings, next to a map of the street sensors](docs/images/dashboard-explore.png)

### Compare and shortlist campaign locations

![Shortlist page: five sites ranked by weekly passers with 80% intervals on one shared scale, and details of the selected site below](docs/images/dashboard-shortlist.png)

### Ask about locations or the model

![Ask panel open beside the shortlist: Claude explains from the project documentation why the model predicts weekly traffic](docs/images/dashboard-ask.png)

## Overview

Media planners need to prioritize candidate advertising locations before they have complete screen, inventory, and price data. This project turns public pedestrian counts and location context into a transparent first-pass decision workflow.

1. Select an Amsterdam coordinate.
2. Estimate typical weekly pedestrian exposure.
3. Inspect the prediction interval and local reliability evidence.
4. Compare saved candidates for a campaign objective.
5. Produce an evidence-filtered shortlist for field validation.

The result is a static interactive dashboard backed by a reproducible Python pipeline. It supports screening and relative ranking and does not predict campaign ROI.

- [Architecture and bounded agent](docs/architecture.md)
- [Methodology](docs/methodology.md)
- [Model card and field-validation gaps](docs/model_card.md)
- [Results and failure cases](docs/results_summary.md)
- [Self-review of agent boundary cases](docs/self_review.md)

When GitHub Pages is enabled, the repository root opens the live dashboard automatically through `index.html`.

## Questions it answers

The tool is meant for the first round of site screening:

- Which candidate locations deserve field validation first?
- What evidence supports or weakens each estimate?
- How does the shortlist change for exposure, tourism, retail, or commuter campaigns?

Campaign rules remain separate from the footfall model. Business preferences filter and rank existing evidence; they do not alter the predicted traffic.

## Key results

The model is trained on 65 weeks of Amsterdam Crowdmonitor history and 25 usable location anchors. Every reported held-out prediction is made without training on that location.

| Measure | Result |
| --- | ---: |
| Selected model | Huber-Ridge log-linear regression |
| LOOCV RMSE on log scale | 0.567 |
| Mean-baseline LOOCV RMSE on log scale | 1.506 |
| Median held-out percentage error | 33.2% |
| LOOCV rank correlation | 0.874 |

The model is useful for relative screening and ranking but is not precise enough to replace fieldwork. The [results summary](docs/results_summary.md) documents model comparisons, rejected features, and the largest failure cases.

## What the dashboard does

- Estimate typical weekly passers for a map-selected location
- Show an approximate 80% prediction interval
- Report comparable-anchor support, similar-anchor error, historical stability, and extrapolation evidence
- Compare candidates using retail, horeca, transit, tourism, and shopping-area context
- Filter and rank candidates for four campaign objectives and three evidence policies
- Explain shortlist status, caution signals, comparable anchors, and model drivers
- Keep all numerical answers grounded in deterministic model artifacts
- Answer chat questions through an optional Cloudflare Worker that lets Claude choose the tool and answer from the documentation, with the rule-based planner as fallback (`worker/README.md`)
- Reuse the same versioned runtime through the Dashboard, JSON CLI, and repository skill

## Architecture

```mermaid
flowchart LR
    data["Public pedestrian and spatial data"] --> pipeline["Feature and model pipeline"]
    pipeline --> bundle["Versioned runtime bundle"]
    bundle --> core["Deterministic evaluation and shortlist core"]
    core --> dashboard["Static Dashboard"]
    core --> cli["JSON CLI"]
    cli --> skill["Repository Skill / Codex Plugin"]
    dashboard --> assistant["Bounded in-dashboard assistant"]
```

The published dashboard is static: model coefficients, compact features, validation evidence, and product rules are bundled into the generated HTML. See the [architecture note](docs/architecture.md) for component responsibilities.

Agent-facing integrations use `outputs/runtime/runtime_bundle.json`, a compact versioned copy of the same dashboard context. `src/agent_cli.py --json` provides a deterministic adapter, and `.agents/skills/zap-location-intelligence/` teaches an agent how to invoke it without duplicating model logic. Codex can discover the repository skill after cloning and opening the project; `.codex-plugin/plugin.json` also packages the same skill for installable-plugin workflows.

## Run locally

The committed dashboard does not require a package install.

```bash
make serve
```

Open [http://127.0.0.1:8767/dashboard_agent.html](http://127.0.0.1:8767/dashboard_agent.html). Internet access is needed for the map libraries and basemap; the model outputs and location features are bundled into the page.

## Verify the repository

The core pipeline uses the Python standard library.

```bash
make verify
```

This compiles the Python source and runs unit tests for statistical helpers, geometry, coordinate boundaries, model artifacts, output schemas, prediction intervals, browser/Python prediction parity, shortlist-rule parity, and published-dashboard contracts. GitHub Actions runs the same command on every push and pull request.

## Use the agent interface

```bash
python3 src/agent_cli.py --json "Estimate 52.3731 4.8922"
python3 src/agent_cli.py --json "Build a strict tourism top 3 shortlist"
python3 src/agent_cli.py "Rank 52.3731 4.8922, 52.3780 4.9000 and 52.3600 4.8850 for retail"
```

These commands work from a fresh clone without downloading the raw-data cache. They return structured evidence for a bounded agent or skill; by default they do not call a language model.

The CLI returns a structured `unsupported_decision` instead of a prediction for CPM, ROI, price, inventory, buying approval, live/hourly traffic, demographics, or screen-visibility requests, with the documentation sections that explain the limit. Requests it cannot route return `out_of_scope` instead of a default shortlist. Built-in shortlist examples use historical training anchors, not live ZAP inventory.

### Ask about method and limits

```bash
export ANTHROPIC_API_KEY=...   # kept in your shell, never in the repository
python3 src/agent_cli.py "Which robustness checks were run?"
python3 src/agent_cli.py --doc-mode rag "What is the model card's intended use?"
```

Questions that no deterministic tool handles are answered from the documentation by Claude Haiku, with section citations. `--doc-mode full` (default) places all documentation in the prompt; `rag` retrieves the top three sections with BM25 first. Every number in an answer must appear in a cited section or the answer is withheld. Location estimates, shortlists, and model metrics never come from the language model. Without a key, the CLI behaves as before and points to the relevant documents.

```bash
python3 src/agent_cli.py --router llm "Is Damstraat busy on Saturday afternoons?"
```

`--router llm` lets Claude Haiku choose the tool instead of the fixed keyword rules. It picks a tool and options such as objective and evidence policy; coordinates and every number still come from the deterministic tools, and without a key the keyword rules answer.

### Evaluate the assistant

```bash
make eval        # routing for CLI and dashboard; offline, deterministic
make eval-docs   # documentation answers in full and rag mode; uses the API (a few US cents)
make eval-router-dev       # language-model router on the development set; uses the API
make eval-router-holdout   # held-out set, run once after the router prompt is frozen
```

The [assistant evaluation](docs/assistant_evaluation.md) reports the method and scores, including a held-out question set that was not used to tune the rules.

## Rebuild the model

To download the public source data and regenerate the core model and dashboard:

```bash
make pipeline
```

To rebuild from data already cached in `data/raw/`:

```bash
make rebuild
```

Raw source files are intentionally excluded from version control. The committed processed tables, model summaries, and dashboard make the result reviewable without a roughly 200 MB data download. See [data/README.md](data/README.md) for source and file details.

## Repository guide

```text
app/                 Current dashboard plus preserved product iterations
data/processed/      Compact modeling tables
docs/                Product, architecture, method, model, and results notes
outputs/tables/      Model artifacts and experiment summaries
outputs/runtime/     Compact versioned runtime bundle
.agents/skills/      Auto-discovered repository skill for Codex
.codex-plugin/       Installable Codex plugin manifest
src/                 Data, feature, modeling, evaluation, and UI pipeline
tests/               Core logic and repository-contract tests
```

`app/dashboard_agent.html` and `src/generate_dashboard.py` are the current V2 product. `dashboard.html` and `generate_dashboard_assistant_v1.py` retain the earlier V1 product iteration.

## Limits

- Training data is small and historical: 25 anchors from 2023-01-02 to 2024-03-25.
- POI and accessibility variables are proxies for pedestrian movement.
- The model does not observe screen direction, visibility, obstruction, dwell time, media cost, availability, or audience demographics.
- Estimates are for Amsterdam and should not be transferred to another city without recalibration.
- Predictions describe association and screening value, not causal campaign lift.

The tool is for early-stage screening. The [model card](docs/model_card.md#decision-gaps-and-field-validation) lists what to check during field validation before any media-buying decision.

## Data sources

- [Amsterdam Open Data API](https://api.data.amsterdam.nl/v1) for Crowdmonitor and official spatial context
- [OpenStreetMap](https://www.openstreetmap.org/copyright) for shops, tourism, lodging, and transit context

## License

Original code and documentation are available for portfolio evaluation under the [Portfolio Source License](LICENSE). Third-party datasets and services remain subject to their original provider terms.
