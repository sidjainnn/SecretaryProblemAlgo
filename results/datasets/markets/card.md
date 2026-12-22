# Dataset card: markets

## Source and license
- `test_predictions.csv` from the public GitHub repository cherry8177/manifold_prediction
  (a third-party popularity model of Manifold prediction markets). Public repository; no license
  file, so use is for research only, with attribution.
- Download date and SHA-256: `meta.json` (`sources`).

## One instance (one hire)
- One batch = 100 markets created in the same quarter; the decision is which one market to
  promote. n = 100.
- Arrival time t is uniform random (the data has no meaningful within-batch time), so order is
  random, which is the ROSP model exactly.
- History: creation cohorts 2025-Q2 and 2025-Q3 (44 batches). Test: 2025-Q4 and 2026-Q1
  (54 batches). Markets beyond a multiple of 100 in a cohort are dropped (fewer than 100 per cohort).
- Exactly the Meeting 4 batches: `tests/test_datasets_interface.py` checks the Task 0 batch hash.

## Value
- Popularity score, 0 to 100 (a percentile, so capped at 100), plus 1e-6 tie-breaking noise
  (Meeting 4). All values > 0.

## Predictors (weak to strong)
| predictor | kind | what it is | median rel. error | rows err > 0.63 | top pred is best | blind trust |
|---|---|---|---|---|---|---|
| weak | rule | mean history popularity of the market's family | 0.35 | 25% | 0% | 0.53 |
| provided | external | the repository's regression model, out-of-time test predictions | 0.32 | 22% | 0% | 0.72 |

Every test batch has at least one prediction with error above 0.63, so Algorithm 1 always
switches at some point if it sees that candidate.

## Value shape
Median test batch: second best / best = 0.987, 8 markets within 90% of the best, mean / max =
0.52, Dynkin's expected ratio 0.62. Many near-best candidates (Task 3).

## Caveats
- Arrival order is synthetic (random), so order effects cannot be studied here.
- The provided model was trained by a third party; we do not know its exact training window,
  only that these are its out-of-time test predictions.
- A stronger in-house predictor (LightGBM on market features) is planned for the scenario matrix.

## Reproduce
`python experiments/datasets_v2/run_markets.py 0` (seed 0, about 15 s with cached data).
