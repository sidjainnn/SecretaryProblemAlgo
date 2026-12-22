# Dataset card: llm

## Source and license
- `AzureLLMInferenceTrace_conv_1week.csv`, Azure Public Dataset (Microsoft), released under
  CC-BY-4.0 by the Azure Public Dataset project.
- Download date and SHA-256: `meta.json` (`sources`).

## One instance (one hire)
- One batch = one hour; the decision is which request gets a dedicated slot. 1% of all
  requests sampled with the seed, then 500 per hour. n = 500.
- Arrival time t = real time within the hour, so order is chronological (real), not random.
- History: the first 2 days (48 hours). Test: the remaining 5 days (120 hours). No hour was
  dropped (all had at least 500 sampled requests).
- Exactly the Meeting 4 batches: `tests/test_datasets_interface.py` checks the Task 0 batch hash.

## Value
- Generated (output) tokens of the request, plus 1e-6 tie-breaking noise. All values > 0.
- Output is capped at 1,024 tokens by the service, so 12.5% of batches have a near-tied
  maximum at the cap (resolved only by the noise).

## Predictors (weak to strong)
| predictor | kind | what it is | median rel. error | rows err > 0.63 | top pred is best | blind trust |
|---|---|---|---|---|---|---|
| weak | rule | history median of output tokens by hour of day | 0.85 | 65% | 1% | 0.11 |
| lgbm | fitted (history) | Meeting 4 LightGBM: log context tokens, hour, weekday | 0.69 | 55% | 0% | 0.19 |
| lgbm_lag | fitted (history) | LightGBM plus lagged arrival-time features (at least 5 minutes old) | 0.69 | 54% | 0% | 0.21 |

All three are weak: output length is hard to predict from the prompt.

## Value shape
Median test batch: second best / best = 0.90, 1 to 2 requests within 90% of the best,
mean / max = 0.11, Dynkin's expected ratio 0.59. Heavy right tail with a hard cap.

## Caveats
- The cap creates ties at the maximum; results depend on tie-breaking noise in those batches.
- One week only, so seasonal shift cannot be studied.

## Reproduce
`python experiments/datasets_v2/run_llm.py 0` (seed 0, about 15 s with cached data; the first
run downloads the 1.1 GB trace).
