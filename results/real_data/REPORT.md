# Part B report: Prof. Musco's requests on real data

Data: the Meeting 4 batches, reproduced exactly (`tests/test_realdata.py` checks batches,
arrival times, jittered values, the LightGBM predictions and Algorithm 1's expected values
against `secretary_batches.py`, which is unchanged). Manifold: 54 test batches of 100 markets.
Azure LLM: 120 hourly test batches of 500 requests. All numbers below are averages over real
batches with 95% CIs over batches; none of them is a worst-case bound. Full tables:
`summary.md`, `prophet_stochastic.md`; per-batch rows: `per_batch.csv`; switch logs:
`results/switch_log/real_*.csv` (shared schema).

## 1. Predictor ladder (mentor item 2)

| dataset | predictor | median abs rel error | share of candidates with error > theta (0.63) |
|---|---|---|---|
| LLM | weak (hour-of-day median) | 0.857 | 0.650 |
| LLM | LightGBM (Meeting 4) | 0.684 | 0.544 |
| LLM | LightGBM + lag features | 0.682 | 0.540 |
| Manifold | weak (history-cohort mean per family) | 0.351 | 0.248 |
| Manifold | provided | 0.316 | 0.222 |

Negative result: the trace only has timestamp, context length and generated tokens, and lag
features of recent traffic did not improve on the Meeting 4 model (0.682 vs 0.684). We do not
have a stronger LLM predictor from this data. Manifold has no features, so its ladder has two
rungs.

Effect on the algorithms (mean ratio E[value]/v*):

| dataset | predictor | Dynkin | blind trust | FY | FY refined | Karisani ROSP |
|---|---|---|---|---|---|---|
| LLM | weak | 0.625 | 0.119 | 0.703 | 0.703 | 0.683 |
| LLM | LightGBM | 0.625 | 0.197 | 0.703 | 0.698 | 0.683 |
| LLM | LightGBM + lag | 0.625 | 0.215 | 0.703 | 0.696 | 0.683 |
| Manifold | weak | 0.585 | 0.529 | 0.623 | 0.550 | 0.568 |
| Manifold | provided | 0.585 | 0.717 | 0.644 | 0.731 | 0.590 |

Switch rates: FY and Karisani ROSP switch in 100% of LLM batches and 96% of Manifold batches
under every predictor. FY refined switches in 96 to 100% (LLM) but only 11% (Manifold,
provided) and 24% (Manifold, weak). CIs for every cell are in `summary.md`; LLM CIs are about
plus or minus 0.07, Manifold about plus or minus 0.13.

Semi-synthetic ladder (real values, prediction = value x exp(sigma Z)): at sigma <= 0.1 every
learning-augmented algorithm is above 0.96; at sigma = 0.2 the max-error rules start switching
(33 to 75% of batches) and fall to 0.72 to 0.80 while blind trust stays above 0.91; by
sigma = 0.4 they are at Dynkin's level.

## 2. Why does Algorithm 1 switch? (mentor items 3 and 4)

Karisani ROSP, triggers on real batches:

| | Manifold weak | Manifold provided | LLM weak | LLM LightGBM | LLM + lag |
|---|---|---|---|---|---|
| switch rate | 0.963 | 0.963 | 1.000 | 1.000 | 1.000 |
| trigger in top 10% of batch | 0.000 | 0.000 | 0.133 | 0.167 | 0.158 |
| trigger could beat ihat | 0.000 | 0.000 | 0.358 | 0.350 | 0.317 |
| trigger over-predicted | 1.000 | 1.000 | 0.642 | 0.625 | 0.600 |
| trigger in bottom 10% of batch | 0.33 | 0.40 | 0.16 | 0.21 | 0.20 |
| median trigger value percentile | 0.15 | 0.13 | 0.31 | 0.28 | 0.31 |

The earlier hypothesis that near-zero values drive the switches is only partly right. Triggers
in the bottom 1% of a batch are rare (0 to 2%). On Manifold, every trigger is an over-predicted
market from the lower part of the batch (median value about 21 on a 0 to 100 scale), never a
top-10% market. On LLM, more than half of all requests miss by more than theta, so the first
arrival or two almost always triggers; the trigger is close to a random request.

Did switching help? Ratio vs ratio_without_switch (the value of ihat, which prediction mode
would have hired):

- **LLM**: in every group, switching raised the ratio by 0.37 to 0.60, with CIs excluding 0
  (for example Karisani ROSP, LightGBM, trigger not top-10%: 0.693 vs 0.193). Even triggers
  from low-value requests were followed by better outcomes, because ihat itself is a poor pick
  under these predictors (blind trust 0.12 to 0.22).
- **Manifold, provided predictor**: switching lowered the ratio on average: -0.13
  [-0.27, +0.01] for Karisani ROSP and -0.08 [-0.21, +0.06] for FY. Both CIs contain 0.
- **Manifold, weak predictor**: +0.04 [-0.10, +0.18] (Karisani ROSP), +0.10 [-0.04, +0.23] (FY).

So on these data, switches triggered by low-value candidates were helpful on LLM, where the
predictor is weak, and inconclusive on Manifold. FY refined, which ignores errors that cannot
matter, had the highest Manifold ratio with the provided predictor (0.731 vs 0.590 for
Karisani ROSP), consistent with the synthetic irrelevant_bad_prediction result, but the CIs
overlap.

## 3. Prophet with per-candidate distributions (mentor item 1)

Each candidate gets its own distribution built from the same predictor the learning-augmented
algorithms use, fitted on training rows only:
- `residual_global`: value = prediction x ratio, ratio drawn from all training actual/pred ratios;
- `residual_binned`: same, ratios taken from the training decile of the prediction;
- `additive_binned`: value = prediction + residual, per decile (suits the bounded 0 to 100
  Manifold score). Manifold values are capped at 100 in every model.
The threshold is the median of the maximum, solved from the per-candidate CDFs. Sources are
printed in every table.

**Calibration.** If the distributions were right, the realized batch maximum would fall below
the threshold in about half the batches. It falls below in 52 to 66% for the weak predictors
but in 74 to 100% for LightGBM and Manifold's provided predictor. The multiplicative global
model is worst (100%): pooled ratios have a heavy right tail, so 100 or 500 independent draws
overstate the maximum. Realized ratios follow: prophet gets 0 to 0.48 on real batches,
below Dynkin (0.59 to 0.62).

**Stochastic benchmark, E[ALG]/E[max]** (values redrawn from the distributions, 12 batches per
cell, `prophet_stochastic.md`). Inside its own model prophet gets 0.50 to 0.63 (0.99 in one
degenerate Manifold cell where many draws hit the cap), consistent with the 1/2 guarantee.
The switching algorithms (FY, FY refined, Karisani ROSP) get 0.52 to 0.76 in the same model, and blind
trust 0.10 to 0.75.

Reading: the per-candidate model fixes the mentor's objection to the pooled threshold, and it is
internally consistent, but the independence assumption and the residual tails make it
miscalibrated on the real maxima. Prophet's poor realized ratios come from that
miscalibration, not from the threshold rule.

## Limits

- One time split per dataset, batches as in Meeting 4. CIs are over batches; runs of
  different algorithms on the same batch are paired, not independent.
- Karisani COSP is not run on real data: real arrival times fix ihat's time.
- `trigger_could_beat_ihat` follows the schema definition (v > vhat(ihat)/(1 + theta)).
