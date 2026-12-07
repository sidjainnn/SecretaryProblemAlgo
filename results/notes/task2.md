# Task 2: prophet algorithms in the simulator

**Commands:**
- `.venv/bin/python experiments/task2/run_real.py`: real data, seeds 0 to 9, about 7 minutes with 6 workers.
- `experiments/task2/paired.py`: paired differences.
- `experiments/task2/calibration.py`: checks the fitted distributions.
- `experiments/task2/robust_worstcase.py`: worst-case search.
- `.venv/bin/python -m secretary.check "secretary.algorithms:<Plugin>"`: synthetic validation of one plug-in.
- Outputs go to `results/task2/`.

**Reporting conventions:**
- Every prophet number is a **stochastic benchmark, E[ALG]/E[max]**, or an average over real batches.
- None of them is a worst-case competitive ratio, and none is plotted on the same axis as one.

## 1. What was built

All are plug-ins with the standard interface, registered in `secretary/algorithms/__init__.py`.

| plug-in | rule | claimed guarantee | source |
|---|---|---|---|
| `Prophet` (existing) | single threshold T = median of max_i X_i | E[ALG] >= E[max]/2, any order | Samuel-Cahn 1984 |
| `HalfEmax` | single threshold T = E[max]/2 | 1/2, any order | Kleinberg and Weinberg 2012 (single item) |
| `ProphetSecretarySingle` | single threshold with Pr[max <= T] = 1/e | 1 - 1/e, random order, continuous distributions | Ehsani, Hajiaghayi, Kesselheim, Singla, SODA 2018, arXiv 1710.11213 v2, Sec. 5.1, Thm 19 |
| `ProphetSecretaryEHLM` | k-th arrival faces tau_k = alpha_k E[max], alpha_n = 1/(n+1), alpha_k = (n alpha_{k+1} + 1)/(n+1) | alpha_1(n): 5/9 at n = 2, tending to 1 - 1/e | Esfandiari, Hajiaghayi, Liaghat, Monemizadeh, ESA 2015, arXiv 1507.01155, Thm 1 |
| `PredictedPriorMaxProb(beta)` | accept a record x at time t if F~(x) > theta(t) (details below) | P(best) >= alpha(beta) if F~ = F, >= beta for any F~ | Bai, Huang, Lee, Li, arXiv 2511.03289, Thm 2 |
| `RobustProphet` | median threshold until some error exceeds theta, then Dynkin | none claimed (our variant) | this repo |

- Every rule cites its paper and its exact threshold rule in its docstring.
- `ProphetSecretaryEHLM` indexes thresholds by arrival position, as in the paper, not by arrival time.
- **How `PredictedPriorMaxProb` sets theta(t):**
  - theta(t) = 1 before lambda1, which means nobody is accepted.
  - Between lambda1 and lambda2 it is the paper's theta_n^prob(t), the root of their Lemma 8 equation.
  - After lambda2 it is 0, so any record is accepted.
  - lambda1 and lambda2 are the two roots of -lambda ln lambda = beta.
  - The checked constants: gamma = 0.8043, alpha(0) = 0.5802 (Gilbert-Mosteller), alpha(1/3) = 0.4823, lambda(1/3) = (0.2204, 0.5385).
  - beta = 1/e gives Dynkin.

**Supporting pieces:**
- `secretary/distfamilies.py`: synthetic families with known distributions (below).
- `secretary/check.py` gains two gates:
  - **ST:** E[ALG]/E[max] reaches the guarantee on each family, with a fresh-seed recheck at 10x samples before any failure counts. For rules with `any_order` it also tests the tight example in the worst order.
  - **PB:** P(hire the best) for predicted-prior rules.
- `ADDING_AN_ALGORITHM.md` documents the new optional attributes.
- `realdata.fit_residual_model` gains `cap_mode="condition"` (section 3).

## 2. Validation on synthetic data, before any real data

**Families tested:**
- LogNormal per candidate: n = 2, 10, 50; sigma 0.5, 1.0, 0.3.
- Pareto with tail 1.5 and 3.0 (n = 10, 20).
- i.i.d. Uniform(0, 1) (n = 10) and i.i.d. Exp(1) (n = 20).
- A continuous version of the classic two-point tight example: X1 near 1, and X2 near 0 or near 1/p.

**Result:** every rule passes on every family.
- 4,000 draws per family; the upper end of the 95% interval is at or above the guarantee in every case.
- Output: `python -m secretary.check`; also `tests/test_prophet_variants.py`.

**Lowest value per rule, against its guarantee:**

| rule | guarantee | lowest E[ALG]/E[max] over the families |
|---|---|---|
| median of max | 0.5 | 0.525 (i.i.d. uniform) |
| E[max]/2 | 0.5 | 0.677 (LogNormal n = 50) |
| single 1/e quantile | 0.632 | 0.663 (i.i.d. uniform) |
| Esfandiari et al. | alpha_1(n), 0.556 to 0.629 | 0.744 (two-point) |

**The tight example is tight.** With the safe value arriving first (p = 0.01), median-of-max scores 0.497 [CI up to 0.545] and E[max]/2 scores 0.502. These match the 1/2 that the theory says cannot be beaten in the worst order.

**Predicted prior, P(hire the best), i.i.d. Exp(1) and Uniform(0, 1), 20,000 runs each:**

| case | beta = 0 (n = 5, n = 30) | beta = 1/3 (n = 5, n = 30) |
|---|---|---|
| correct prior | 0.616, 0.588 | 0.499, 0.486 |
| guarantee | alpha = 0.580 | alpha = 0.482 |
| wrong prior (scale off by 20x or 100x) | as low as 0.006 | 0.334 to 0.350 |
| guarantee | 0 | 1/3 |

Both bounds hold with both priors, and at n = 30 the correct-prior values sit close to alpha.

## 3. The distributions used on real data, and where they came from

**Per-candidate distribution (prediction-based prior):**
- Value = prediction x a residual ratio.
- The ratio is drawn from the training rows' actual / prediction, binned by prediction decile (`fit_residual_model`, kind `residual_binned`).
- Predictors: the provided Manifold predictions; LightGBM for LLM.
- Only training rows are used, the same split as Tasks 0 and 1.
- Each seed's exact source string is in `results/task2/meta.json`.

**Cap handling (decided after a calibration check, before looking at algorithm scores):**
- **The first version clipped values at the cap,** putting a point mass at the cap. That made the model's batch maximum far too high on Manifold:
  - P_model(max >= 99.9) = 0.54, while only 5% of real test batches reach 99.9.
  - The model also put mass above any value ever seen on LLM.
  - The check is the PIT of each test batch's maximum, u = prod_i F_i(observed max), which should be Uniform(0, 1). Its mean was 0.25 (markets) and 0.30 (LLM).
- **Now the distribution is conditioned on value <= cap.** The cap is 100 on Manifold (a known property of the popularity score) and the largest history value on LLM.
- **Calibration after the change** (`results/task2/calibration.csv`):

| | PIT mean (calibrated: 0.5) | share below 1/e (calibrated: 0.37) |
|---|---|---|
| Manifold | 0.53 | 0.37 |
| LLM | 0.41 | 0.47 |

- **LLM is still off** because real LLM values have an atom at the 1,024-token output cap (65% of batch maxima equal 1,024), and a multiplicative residual model cannot reproduce it.
- **Per-candidate PITs look calibrated** on both datasets (mean 0.50; 10.5 to 11.6% above 0.9).

**Shared prior for `PredictedPriorMaxProb`:**
- One prior for every candidate: the empirical distribution of all history values, ignoring predictions.
- The paper's model has one shared prior and i.i.d. values, so its guarantee does **not** carry over to real batches. The values aren't i.i.d., and the scored objective is value, not P(best).

## 4. Real data: average over real batches

**Setup:**
- Test batches for data seeds 0 to 9: 54 market batches and 120 LLM batches per seed.
- Each batch is scored as its expectation over random arrival orders. The single-threshold rules and Dynkin are exact; the others use 200 common random orders per batch.
- The intervals are over seeds (t, 10 seeds).
- This is not E[ALG]/E[max] and not a worst-case ratio.

| dataset | rule | ratio of sums | mean per-batch ratio | P(hire the best) |
|---|---|---|---|---|
| Markets | Dynkin (1/e) | 0.624 | 0.624 | 0.368 |
| Markets | Algorithm 1 (ROSP) | 0.660 | 0.660 | 0.350 |
| Markets | Dynkin, cutoff tuned on history (Task 1, tau = 0.07) | 0.854 | | 0.186 |
| Markets | median of max | 0.585 ± 0.035 | 0.579 | 0.470 |
| Markets | E[max]/2 | 0.723 | 0.723 | 0.019 |
| Markets | single 1/e quantile | 0.726 ± 0.044 | 0.720 | 0.510 |
| Markets | Esfandiari et al. | 0.798 | 0.798 | 0.029 |
| Markets | robust prophet (capped) | 0.679 | 0.679 | 0.116 |
| Markets | predicted prior, beta = 0 | 0.827 ± 0.025 | 0.823 | 0.570 |
| Markets | predicted prior, beta = 1/3 | 0.698 ± 0.014 | 0.697 | 0.480 |
| LLM | Dynkin (1/e) | 0.585 | 0.587 | 0.368 |
| LLM | Algorithm 1 (ROSP) | 0.613 | 0.614 | 0.365 |
| LLM | Dynkin, cutoff tuned on history (Task 1, tau = 0.12) | 0.712 | | 0.254 |
| LLM | median of max | 0.353 ± 0.052 | 0.306 | 0.269 |
| LLM | E[max]/2 | 0.673 | 0.683 | 0.073 |
| LLM | single 1/e quantile | 0.579 ± 0.063 | 0.525 | 0.416 |
| LLM | Esfandiari et al. | 0.763 | 0.772 | 0.143 |
| LLM | robust prophet (capped) | 0.547 | 0.548 | 0.331 |
| LLM | predicted prior, beta = 0 | 0.727 ± 0.016 | 0.688 | 0.532 |
| LLM | predicted prior, beta = 1/3 | 0.643 ± 0.009 | 0.627 | 0.461 |

- Intervals not shown are at most ±0.006.
- With the order as in the data (real time order for LLM), every rule moves by at most 0.015 (`real_summary.csv`).

**Paired differences, ratio of sums, bootstrap over batches with each batch's seeds kept together (`paired.csv`):**

| rule minus Algorithm 1 | Markets | LLM |
|---|---|---|
| Esfandiari et al. | +0.138 [0.134, 0.141] | +0.150 [0.145, 0.155] |
| predicted prior, beta = 0 | +0.167 [0.144, 0.189] | +0.115 [0.091, 0.138] |
| E[max]/2 | +0.063 [0.060, 0.066] | +0.060 [0.054, 0.066] |
| predicted prior, beta = 1/3 | +0.038 [0.027, 0.049] | +0.031 [0.020, 0.041] |
| single 1/e quantile | +0.066 [0.031, 0.100] | -0.034 [-0.067, -0.002] |
| robust prophet (capped) | +0.019 [0.015, 0.022] | -0.066 [-0.067, -0.065] |
| median of max | -0.075 [-0.116, -0.035] | -0.260 [-0.291, -0.230] |

**Against Dynkin with the cutoff chosen on history batches,** paired over the 10 seeds (`vs_tuned_dynkin.csv`):
- **Markets:** tuned Dynkin beats every prophet rule. The closest is predicted prior with beta = 0, at -0.026 [-0.053, -0.000], which is within noise.
- **LLM:** Esfandiari et al. is above it, +0.051 [0.047, 0.055]. Predicted prior with beta = 0 is +0.016 [-0.002, 0.033], within noise. Every other rule is below.

**Plain reading:**
- **The rules that do well hire someone good early.** Esfandiari et al. and E[max]/2 set low thresholds (a fraction of E[max]) and almost never leave a batch empty. They rarely hire the very best (P(best) 0.02 to 0.14), but on these batches many candidates are close to the best (Task 1), so value stays high. This is the same mechanism that makes the small Dynkin cutoff win in Task 1.
- **The two quantile rules often hire nobody.** Median-of-max and the 1/e quantile set high thresholds, and a batch whose maximum falls below the threshold scores 0. That happens in 42% (median, markets) to 69% (median, LLM) of batches. On LLM, the model overstates the maximum (calibration above), which makes this worse.
- **The predicted-prior rule with beta = 0 is the best single rule on markets** and close to the best on LLM, with the highest P(best) of any rule (0.53 to 0.57). It still doesn't beat history-tuned Dynkin on markets.

## 5. Stochastic benchmark, E[ALG]/E[max]

**Setup:**
- Data seed 0; 12 test batches per dataset.
- Values are redrawn 150 times per batch from the fitted per-candidate distributions, with uniform arrival times.
- E[max] comes from 50,000 draws.
- Intervals are over batches.
- This is the world in which the prophet guarantees apply (independent values, known distributions, random order), apart from LLM's empirical step-function distributions.

| rule | Markets | LLM |
|---|---|---|
| median of max | 0.502 ± 0.027 | 0.535 ± 0.028 |
| E[max]/2 | 0.723 ± 0.009 | 0.658 ± 0.008 |
| single 1/e quantile | 0.637 ± 0.027 | 0.670 ± 0.022 |
| Esfandiari et al. | 0.793 ± 0.004 | 0.752 ± 0.007 |
| robust prophet (capped) | 0.681 ± 0.020 | 0.577 ± 0.018 |
| predicted prior, beta = 0 | 0.756 ± 0.024 | 0.752 ± 0.023 |
| predicted prior, beta = 1/3 | 0.669 ± 0.017 | 0.641 ± 0.025 |
| Algorithm 1 (ROSP), for reference | 0.663 ± 0.018 | 0.632 ± 0.024 |

- Every guarantee holds here within the intervals: median 1/2, E[max]/2 1/2, 1/e quantile 0.632, Esfandiari about 0.632.
- Median-of-max on markets sits right at 1/2.

## 6. Robust prophet: worst case

`results/task2/robust_worstcase.csv`: worst-case search with an exact recheck, ROSP. These are adversary-found values, which can refute a bound but never prove one.

| rule | n = 2 | n = 3 | n = 4 | n = 5 | ratio at eps = 0 (n = 5) |
|---|---|---|---|---|---|
| Fujii and Yoshida | 0.2150 | 0.2150 | 0.2150 | 0.2150 | 1 |
| Algorithm 1 (ROSP) | 0.2222 | 0.2222 | 0.2278 | 0.2278 | 1 |
| robust prophet, uncapped (sigma 0.5) | 0 | 0 | 0 | 0 | 0 |
| robust prophet, capped (sigma 0.5 or 0.2) | 0.200 | 0.084 | 0.040 | 0.040 | 0.828 |

- **No robustness floor was found for the robust prophet; its worst case falls with n.**
- **Why:** before any large error shows up, the threshold rule hires the first value above T. An adversary makes the true best candidate badly under-predicted and puts a value just above T early, so it is hired before the error is ever seen.
- **The uncapped version can score 0 even with perfect predictions,** because its LogNormal prior sets T above every value.
- **The capped version is not consistent either** (0.83 at eps = 0, n = 5), because it hires the first value above T rather than î.
- **Conclusion:** prophet-then-Dynkin, as specified in the task, does not give a worst-case guarantee. Getting one would need the prediction phase to wait for î (as FY and Algorithm 1 do), which gives up the prophet threshold.
- This is a negative result about our own variant, not about any paper.

## 7. arXiv 2511.03289 ("Optimal Stopping with a Predicted Prior")

- **Implemented:** MaxProb (Theorem 2). It fits the interface: one shared predicted cdf, a time-dependent acceptance threshold, and an exact closed form for the threshold.
- **Not implemented:** MaxExp (Theorem 1, value objective). Its threshold comes from a numerical solution of an integral inequality (their Appendix B), combined with implicit sharding of the arrival sequence. That is a separate numerical project with no closed form to validate against.
- **Their model differs from ours in two ways:**
  - One i.i.d. prior instead of per-candidate predictions.
  - The objective is P(best).
  - So neither guarantee transfers to our real batches.
  - A version with per-candidate predicted priors would be a natural extension.
- **Flag for Prof. Musco / Mohammadreza:** whether a MaxExp port is worth it.

## How confident we are

- **High that the implementations match the papers.** Each constant is checked against the paper (tests), every guarantee holds on 8 synthetic families, and the tight example reaches its known value of about 1/2.
- **High on the real-data ranking** among the strong rules (Esfandiari, predicted prior beta 0, E[max]/2 against Algorithm 1). Every interval excludes 0 by a wide margin.
- **Medium on the quantile rules** (median, 1/e quantile). They depend on the fitted distributions being calibrated, and on LLM they are not (section 3). The cap handling was changed after a calibration check, though before any algorithm score was looked at.

## What would change the conclusion

- **A distribution model that reproduces the 1,024-token atom on LLM** would change the two quantile rules there.
- **Batches with one standout candidate:** low-threshold rules (E[max]/2, Esfandiari) would lose value there, and the ranking against Dynkin could flip.
- **Small batches:** the guarantees for Esfandiari et al. weaken (alpha_1 = 5/9 at n = 2).
