# Phase 1 report: simulator, validation gates, synthetic switch and prophet analyses

Sources of truth: Karisani et al., arXiv 2601.07482 (wins any conflict); Fujii and Yoshida,
arXiv 2306.08340 (FY) as supporting literature.

## What was built

- `secretary/core.py`: `Instance` (positive, distinct values and predictions; `eps`,
  FY Section 6.1 `eps_refined`, optional per-candidate distributions with a required
  `dist_source`), the `Algorithm` plug-in interface (hire probabilities, COSP fixed times,
  declared breakpoints, switch record), arrival sampling and single runs with exact coin
  expectations.
- `secretary/algorithms/`: Dynkin, blind trust, FY Algorithm 1 (theta 0.646, tau 0.313),
  FY refined (Section 6.1 switch rule, `>=` as written there), Karisani Algorithm 1 with the
  COSP (0.58, 0.37, beta 0.64, 0.27, 0.46) and ROSP (0.63, 0.33, 0.34, 0.66) presets, and a
  single-threshold prophet (median of the max, solved from the per-candidate CDFs).
- `secretary/evaluate.py`: Monte Carlo with 95% CIs; exact evaluator for n <= 7 (enumerates
  interval assignments and orders between breakpoints); stochastic benchmark E[ALG]/E[max].
- `secretary/generators.py`: every family takes an explicit error level. Deterministic
  families hit eps exactly (asserted): random_error, heavy_tailed, hard_underpredicted_best,
  fy_adversarial, irrelevant_bad_prediction, threshold_window. Stochastic family:
  per-candidate lognormals with mean, median or sample point predictions.
- `secretary/switchlog.py`: rows in the shared CLAUDE.md schema, written to
  `results/switch_log/sim_*.csv`.
- `secretary/viz/`: animated single-instance timeline (GIF) and summary tables, including the
  neutral switch report and a separate stochastic-benchmark table.
- `experiments/sim_*.py`: demo timelines, ratio vs eps, switch analysis, predictor quality,
  prophet. Each writes data, a `_meta.json` with seeds and parameters, and figures to
  `results/sim/`.

## Validation gates

All 175 tests pass (`.venv/bin/pytest -q`, about 3.5 minutes).

| gate | status | how |
|---|---|---|
| 1 Dynkin | pass | exact evaluator matches the closed-form finite-n success probability to 1e-10 for n = 2..7 and three tau; Monte Carlo matches it at n = 12, 40, 200; large-n limit is -tau ln tau with peak 1/e at tau = 1/e |
| 2 MC vs exact | pass | all 6 plug-ins, n = 4..6, three error levels plus a hard instance, Bonferroni 95% |
| 3 claimed bounds | pass | exact evaluator for n <= 7 over all families, 13 error levels and threshold_window; Monte Carlo at n = 15, 40 with the 10x fresh-seed re-check rule |
| 4 eps = 0 | pass | exact ratio 1.0 for both Karisani presets, FY and FY refined |

Gates 5 and 6 (adversary, verifier) belong to the next phase.

## Results

Separation of claims: none of the numbers below is a proven or verifier-certified bound.
They are exact values or Monte Carlo estimates on the generated instances only.

### Ratio vs eps (`ratio_vs_eps.png`, `ratio_vs_eps.csv`)

Empirical worst over the generated families (n = 6 exact, n = 30 Monte Carlo):

| algorithm | min ratio found | where | smallest margin above claimed bound |
|---|---|---|---|
| Karisani ROSP | 0.2272 (exact) | eps 0.63, hard_underpredicted_best, n = 6 | +0.0002 |
| Karisani COSP | 0.2700 (exact) | eps 0.58, n = 6 | +0.0003 |
| FY | 0.2153 (MC) | eps 0.646, hard family, n = 30 | +0.0002 |
| FY refined | 0.2153 (MC) | same | 0.0000 (at eps 0.05, where ratio = bound) |

The hard family sits right at max{c, (1-eps)/(1+eps)} by construction, so small margins
there are expected; they are not near-violations of the constant c.

### Threshold window (`threshold_window_min.csv`)

Minimum exact ratio with eps just above theta (n <= 6), recorded without interpretation:
Karisani ROSP 0.2278 at eps 0.6301 (stated bound there 0.2269); Karisani COSP 0.2700 at
eps 0.5801 (stated bound 0.2657); FY 0.3685; FY refined 0.2658. No instance in these
families went below the stated bound. The verifier phase will check the window properly.

### Switch analysis (`switch_report.md`, `results/switch_log/sim_switch_analysis_11.csv`)

n = 50, 14,400 runs. Pooled over families:

- Switch rate: FY 0.61, FY refined 0.35, Karisani ROSP 0.62, Karisani COSP 0.66.
- Share of switches triggered by a top-10% candidate: 0.09 to 0.13 for the max-error rules,
  0.87 for FY refined.
- When the trigger was not top-10%, mean ratio minus ratio_without_switch was -0.12 (FY),
  -0.19 (ROSP), -0.22 (COSP), all with CIs excluding 0. When the trigger was top-10%, the
  difference was +0.09 (FY), -0.01 (ROSP, CI contains 0), -0.10 (COSP).
- irrelevant_bad_prediction (one low-value candidate mispredicted, everything else exact):
  mean ratio FY 0.90 to 0.91, Karisani ROSP 0.80 to 0.83, Karisani COSP 0.69 to 0.73,
  FY refined 1.00 (never switches). Staying in prediction mode would have given 1.0.

Caveat: these shares depend entirely on how the synthetic families place errors (uniformly
over candidates), so most triggers are low-value by construction. The real-data switch logs
(Part B) are the ones that answer the mentor's question.

### Predictor quality (`predictor_quality.png`)

On random_error and heavy_tailed (n = 50, average over 30 instances), every switching rule
collapses to about Dynkin's level once eps passes its theta, because the switch rate jumps
to about 1. Blind trust stays at 0.8 to 0.9 under this noise model. FY refined degrades more
gradually. This is average-case behavior under non-adversarial noise, not a robustness claim.

### Prophet, stochastic benchmark (`prophet.png`, `prophet.md`)

E[ALG]/E[max], per-candidate LogNormal(mu_i, sigma), mu_i ~ Unif(0, 2), n = 50, 3000 draws
per point. Prophet is between 0.50 and 0.71 and rises with sigma; the learning-augmented
algorithms are above it for sigma <= 0.25 and below it from about sigma = 0.5 on. Blind trust
falls to 0.07 to 0.4 at large sigma.

## Surprises and doubts

1. One Monte Carlo Dynkin row (n = 30) had its CI entirely below 1/e. A re-check with 10x
   samples and fresh seeds gave 0.366 to 0.372, consistent with 1/e; it was noise (1 of 387
   rows, fewer than the roughly 10 expected one-sided). The plotted "empirical worst" is a
   minimum over noisy estimates and is biased slightly low for that reason.
2. `ihat_arrived_before_switch` is always 0 for Algorithm 1 and FY: if ihat arrives in
   prediction mode it is hired. The field is kept for schema compatibility.
3. FY refined switches far less often but, on hard_underpredicted_best at large eps, its
   average ratio is close to the max-error rules; its advantage shows up when bad
   predictions sit on irrelevant candidates.
4. The exact evaluator needed a floating-point fix (weights normalized, ratio computed before
   weighting) for gate 4 to give exactly 1.0; this was rounding, not a logic bug.
5. The tracked `CLAUDE.md` in this repo is older than the copy one level up (missing "Mentor
   direction" and "Switch log schema"); it was not edited.

## Reproduce

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
cd experiments
../.venv/bin/python sim_demo_timeline.py
../.venv/bin/python sim_ratio_vs_eps.py        # about 3 minutes
../.venv/bin/python sim_switch_analysis.py
../.venv/bin/python sim_predictor_quality.py
../.venv/bin/python sim_prophet.py             # about 5 minutes
```
