# Model Results

Updated on 2026-09-18 from cached Amsterdam weekly Crowdmonitor history.

## Data Coverage

- Weekly history rows: 2,017
- Weekly dates: 65
- History range: 2023-01-02 to 2024-03-25
- Crowdmonitor locations in history: 34
- Usable model anchors with coordinates: 25 after merging one exactly co-located directional pair
- Official horeca points: 3,920
- OSM shop points in candidate bbox: 4,481
- OSM transit points in candidate bbox: 1,500
- OSM tourism/historic points in candidate bbox: 1,711

## Feature Distribution Check

| Feature | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| normal_week_median_passers | 3,415 | 160,390 | 463,537 |
| shop_count_80m | 0 | 13 | 28 |
| horeca_count_120m | 0 | 14 | 78 |
| transit_stop_count_250m | 0 | 6 | 57 |
| distance_to_nearest_transit_m | 9.2 | 151.6 | 345.3 |
| tourism_poi_count_300m | 1 | 38 | 90 |
| in_official_shopping_area | 0 | 0 | 1 |

The distribution check supports the move away from 1-5 manual scoring. Several variables vary meaningfully across the 25 locations, so percentile profiles and regression features are more informative than coarse bands.

## Model Comparison

Leave-one-out cross-validation:

| Model | Alpha | MAE | MAPE | RMSE log |
| --- | ---: | ---: | ---: | ---: |
| Huber-Ridge | 3.0 | 59,344 | 53.0% | 0.567 |
| Lasso | 0.03 | 64,586 | 52.4% | 0.576 |
| Ridge | 3.0 | 63,374 | 54.3% | 0.585 |
| mean baseline | 0.0 | 134,107 | 302.2% | 1.506 |

Huber-Ridge is the production model. It retains the same interpretable linear structure and Ridge regularization, while reducing the influence of a few anchors whose traffic is not explained by the current location features.

## Target and Robustness Experiment

The public sensor metadata confirms that `CS - ri. IJplein (Oost)` and `(West)` are two cameras at the same coordinates. Deleting either camera is arbitrary, while summing may double-count exposure without screen-orientation information. The production target therefore averages exactly co-located sensors week by week into one direction-neutral anchor.

The target pipeline also removes severe local sensor failures below 20% or above five times the raw site median and one citywide incomplete week. Ordinary holidays and seasonal changes remain in the data. The main comparison was:

| Target/model | RMSE log | MAPE | Rank correlation |
| --- | ---: | ---: | ---: |
| Original directional targets + Ridge | 0.590 | 55.1% | 0.858 |
| Direction-neutral targets + Ridge | 0.585 | 54.3% | 0.849 |
| Direction-neutral normal-week targets + Huber-Ridge | 0.567 | 53.0% | 0.874 |
| Plus short nearby roadwork filtering | 0.564 | 52.7% | 0.878 |

Roadwork filtering was rejected for production. Its incremental RMSE gain was only 0.003, while proximity to a registered work does not prove pedestrian disruption. The historical events API returned no records for the training window, so no event adjustment is claimed.

## Feature Experiment

The pipeline tests more than 30 individual additions and grouped feature sets using the same leave-one-anchor-out procedure. The selected compact market-context set adds:

- high-street retail count within 120m
- Amsterdam key-shopping-area membership
- lodging count within 500m
- horeca count within 200m

On the cleaned target, the compact ten-feature Ridge records RMSE log 0.585. Replacing horeca within 200m with 300m lowers Huber-Ridge RMSE to 0.562 but reduces rank correlation from 0.874 to 0.849. The 200m version remains in production because point accuracy and candidate ranking both matter.

Street-network proxies, intersection density, pedestrian-street share, transit hierarchy, and several multi-scale counts were tested but did not improve the held-out result. Screen orientation, visibility, and obstruction remain unavailable for arbitrary coordinates.

## Pedestrian-Network Experiment

A second experiment fetched 239,416 road, footpath, and crossing edges from four bounded regions of Amsterdam's official `loopfietsnetwerk` extract dated 2026-08-16. It tested:

- network length reachable within 400m walking distance
- sampled pedestrian route centrality within 800m
- transit-to-destination route centrality within 800m
- uninterrupted corridor continuity
- local mapped walkway width

The experiment first exposed and corrected an isolated-segment snapping failure at Molensteeg by requiring candidate points and destinations to join the main local walking-network component.

| Feature set | Nested LOOCV RMSE log | Nested MAE | Change in RMSE log |
| --- | ---: | ---: | ---: |
| Prior production features and directional target | 0.590 | 61,387 | baseline |
| + network reach | 0.597 | 58,854 | 1.1% worse |
| + corridor continuity | 0.598 | 62,207 | 1.3% worse |
| + pedestrian route centrality | 0.605 | 59,402 | 2.5% worse |
| + local walkway width | 0.613 | 48,299 | 3.8% worse |
| + all network features | 0.728 | 54,000 | 23.3% worse |

Walkway width reduced MAE but worsened RMSE log and percentage error, indicating uneven gains across high- and low-traffic anchors. None of the network additions improved the primary nested held-out metric, so no network feature was added to the production model. The result does not show that pedestrian routing is irrelevant; it shows that these public-data proxies were not sufficiently reliable with the available spatial anchors. This experiment predates the direction-neutral target and is not used to claim a new production gain.

## Current Main Model

Selected model:

```text
Huber-Ridge regression on log1p(direction-neutral normal-week median), alpha = 3.0, delta = 1.35
```

Validation summary:

- train RMSE log: 0.443
- leave-one-anchor-out RMSE log: 0.567
- leave-one-anchor-out MAPE: 53.0%
- median held-out percentage error: 33.2%
- mean-baseline leave-one-anchor-out RMSE log: 1.506
- leave-one-anchor-out rank correlation: 0.874

Largest positive standardized coefficients:

- `lodging_count_500m`
- `high_street_shop_count_120m`
- `tourism_poi_count_300m`
- `transit_stop_count_250m`

Largest negative standardized coefficient:

- `distance_to_nearest_transit_m`

These coefficients are associations, not causal effects. With only 25 anchors and correlated place features, they should be used to explain the model at a high level rather than interpreted in isolation.

## Important Diagnostic Note

The model still underpredicts some high-performing city-center locations, especially Damstraat. The dashboard exposes the local held-out errors and feature coverage rather than hiding the issue. This suggests that the current feature set still misses some local pedestrian-flow mechanisms, such as:

- exact street-network centrality
- pedestrian corridor continuity
- intersection visibility
- nearby landmarks not fully captured as POI counts
- screen-facing or street-facing exposure quality

This limitation should be actively discussed in the portfolio narrative. It strengthens the project if framed as a validation insight rather than hidden as a model failure.

## How to Use the Outputs

- Use `predicted_weekly_passers` for model-based typical weekly exposure.
- Use percentile profiles for explanation and stakeholder discussion.
- Use scenario ranking only as a campaign-fit view, not as a footfall prediction.
- Use prediction intervals and reliability evidence to decide which sites need field validation.
- Use the custom evaluator for new candidate coordinates.

## Assistant Evaluation

The assistant is scored on an English evaluation set with three groups: A, existing tool requests that must not regress; B, questions about method, results, and limits; C, out-of-scope or unsupported requests that must be declined. Each answer is counted as correct, declined (an honest refusal or scope message), or wrong (the wrong tool answered, or a false data-boundary warning was shown). The CLI is scored in-process; the dashboard is scored by running the published planner functions in Node. See `tests/fixtures/assistant_eval.json` and `src/assistant_eval.py`.

### Routing fixes

| Surface | Set | Questions | Wrong before | Wrong after | Correct before | Correct after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CLI | Development | 34 | 20 | 0 | 12 | 22 |
| Dashboard | Development | 37 | 8 | 0 | 18 | 25 |
| CLI | Held-out | 13 | 7 | 1 | 6 | 9 |
| Dashboard | Held-out | 14 | 2 | 2 | 7 | 8 |

Before the fix, the CLI answered any request it did not recognise with a default shortlist, including "What's the weather in Amsterdam today?" and every methodology question. In the dashboard, ordinary words triggered false boundary warnings: "percentage" and "average" matched the demographics pattern `age`, and "billboard" or "screen" matched screen visibility.

The development set was written alongside the fixes, so its after-fix scores are optimistic. The held-out set of 16 new phrasings was written after the fixes and was not used to tune them. It still exposes three misses: the dashboard does not recognise "top 4 retail locations" as a shortlist request or "compare with nearby anchors" as a location question, and the CLI evaluates "this Saturday at 3pm" as a weekly estimate instead of declining. Pattern matching can be patched case by case but does not generalise to new phrasing; this is the motivation for a language-model planner, which remains future work.

### Documentation answers: full context versus RAG

Questions that no tool handles are answered from the documentation (61 sections, about 4,500 words), either with all sections in the prompt or with the top three BM25 sections. Both modes use the same instructions and the same grounding checks. On the development questions, BM25 places an expected section in its top three for 73% of group B (11 of 15); on the held-out questions, 50% (2 of 4).

| Version | Group B questions | Correct | Declined | Wrong | Cited an expected section | Key-point coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Routing fixed, no documentation answers | 15 | 3 | 12 | 0 | – | – |
| Full context | 15 | 14 | 1 | 0 | 100% | 100% |
| RAG, BM25 top 3 | 15 | 12 | 3 | 0 | 100% | 82% |
| Full context, held-out | 4 | 2 | 2 | 0 | 100% | 100% |
| RAG, BM25 top 3, held-out | 4 | 1 | 2 | 1 | 0% | 50% |

Run on 20 December 2026 with Claude Haiku 5.5; reports are in `outputs/eval/assistant_eval_docs_*.json`. "Correct" counts answers from the validation tool, refusals that cite the right documentation, and documentation answers that cite an expected section. Key-point coverage is the share of expected points a documentation answer states, graded by the same model.

Full context answered 14 of 15 development questions, and every documentation answer cited an expected section and covered its key points. RAG answered 12. Its three refusals (largest failure cases, input features, meaning of the prediction interval) all happened because BM25 did not retrieve the section that holds the answer; the model then said the answer was not in its context instead of guessing. On a fourth question, what to check on site, RAG retrieved a neighbouring section and covered one of three key points. Neither mode stated a number that was missing from its cited sections, and the grounding check withheld no answer.

On the held-out questions, the RAG answer to "What is the main limitation of the model?" is scored wrong because it cites none of the expected sections. Read manually, it describes a real limitation (underprediction at Damstraat) but misses the ones the README lists first (the small anchor set and proxy features): incomplete rather than false.

At this documentation size, about 4,500 words, full context is the better design: every RAG loss traces to a retrieval miss (BM25 recall@3 of 73% on development questions), while the extra cost of sending all sections is a fraction of a US cent per question. Full context remains the default. Retrieval becomes worth it when the corpus outgrows the prompt, for example with field-visit notes, and its recall would need to improve first.

Caveats: the sets are small (15 development and 4 held-out questions); the grader is the same model family as the answerer; and three requests ended in an API error and were counted as declined (B13 in the full-context run, H-B04 in the held-out full-context run, H-B02 in the held-out RAG run). The cause was not recorded; after this run the client retries once on overload and connection errors, detects replies cut off at the token limit, and the report records the error detail. The evaluation sections of this file are excluded from the documentation the assistant answers from.
