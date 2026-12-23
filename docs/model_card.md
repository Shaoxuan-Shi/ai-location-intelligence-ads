# Model Card

## Intended use

Estimate and rank typical weekly pedestrian exposure potential for Amsterdam outdoor advertising candidate sites.

## Not intended for

- Real-time crowd monitoring
- Final media-buying price decisions
- Individual-level targeting
- Causal campaign lift estimation

## Target

Direction-neutral normal-week median passers from Amsterdam Crowdmonitor anchors. Co-located directional sensors are averaged week by week, and only severe sensor failures or clearly incomplete weeks are removed.

## Input features

Production input features:

- retail POI counts within local buffers
- horeca counts within local buffers
- transit stop counts and nearest transit distance
- tourism POI counts
- official shopping-area membership
- high-street retail types within 120m
- horeca within 200m
- lodging within 500m
- key shopping-area membership

## Main model

Huber-Ridge regression on `log1p(direction_neutral_normal_week_median)`, using Ridge regularization with robust residual weighting (`alpha=3`, Huber `delta=1.35`).

## Robustness checks

- ordinary linear regression
- ridge regression with cross-validation
- direction-neutral versus directional target definitions
- severe-anomaly and historical-roadwork week filtering
- stability-weighted Ridge
- lasso-style feature selection if stable
- simple tree benchmark if sample size is sufficient

## Risks

- Small anchor set
- Historical data
- Proxy features
- Spatial autocorrelation
- Direction-specific exposure cannot be estimated without screen orientation or sensor coverage metadata
- Limited transferability outside Amsterdam without recalibration

## Reliability presentation

The interface shows the prediction interval with the estimate. Instead of a single confidence score, the reliability panel reports comparable-anchor feature distance, similar-anchor held-out error, historical weekly spread, and a training-range check that combines single-feature extrapolation with training coverage of the whole feature combination.

## Decision gaps and field validation

The model supports early site screening. A media-buying decision still needs information that is not available for arbitrary coordinates in the current public data.

### Missing decision inputs

| Missing input | Why it matters | Practical next step |
| --- | --- | --- |
| Screen direction and orientation | Total street traffic is not the same as traffic facing the display | Observe approach direction on both sides of the street |
| Sight line and obstruction | Buildings, trees, street furniture, and other screens affect viewability | Record viewing distance and blocked angles during a site visit |
| Dwell time and crossing behavior | A slower audience may be more valuable than a larger passing flow | Observe crossings, queues, stops, and waiting areas |
| Inventory and price | Exposure alone cannot determine value for money | Join the shortlist with availability, format, and CPM data |
| Audience profile | Weekly passers do not describe age, intent, or campaign fit | Add privacy-safe audience or survey data where permitted |
| Current local conditions | Historical counts may not reflect recent construction or route changes | Run short manual counts at relevant times before purchase |

### How to use the current output

1. Use predicted weekly passers to screen and order candidate locations.
2. Use prediction intervals and caution signals to decide where validation matters most.
3. Compare the model estimate with short on-site counts and local route observations.
4. Add commercial and screen-level data before making a final media decision.
