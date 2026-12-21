# Task 3: why do real batches score far above 1/e?

**Reproduce:**
- `.venv/bin/python experiments/task3/run_task3.py`: data seeds 0 to 9, about 4 minutes.
- `experiments/task3/fig_task3.py`: redraws the figures from the CSVs.
- Outputs are in `results/task3/`.

**Setup:**
- Rule: Dynkin with cutoff 1/e.
- Batches: the test batches of the Meeting 4 split. Per seed: 54 market batches of 100, and 120 LLM hours of 500 sampled requests.
- Scoring is exact. Under random order the rule hires the rank-j candidate with probability P_j(n, τ), so a batch's expected ratio is sum_j P_j v(j)/v(1).
- Every number here is an average over real batches, not a worst-case competitive ratio.

## Answer in one paragraph

1/e is Dynkin's chance of hiring the single best candidate, and also its worst-case value ratio. On real batches that chance is still 1/e. The difference is that the value ratio gives credit for hiring someone else, and on real batches the "someone else" is almost as good as the best.
- **The arithmetic:** Dynkin always hires the best with probability 0.368, hires someone else with probability 0.264, and hires nobody with probability 0.368. So the ratio is 0.368 + 0.264 × (how good the other hire is). It can't exceed 0.632.
- **Markets** reach 0.624, because the other hire is worth 97% of the best on average.
- **LLM** reaches 0.587, at 83%.
- **What sets that 97% or 83%:** almost entirely how close the second, third and fourth best are to the best. The top-two gap alone explains 79 to 88% of the batch-to-batch variation.
- **Shuffling values across batches gives the same averages.** Drawing values i.i.d. from each dataset's pooled values reproduces both averages to 0.001, so it's the shape of the value distribution that matters, not anything special about how batches are built.
- **Arrival order doesn't matter,** and the big batch sizes add a little.

## 1. Best-hire probability, and where the ratio comes from

| | Markets | LLM |
|---|---|---|
| P(hire the best), random order | 0.368 | 0.368 |
| P(hire the best), order as in the data | 0.387 | 0.358 |
| P(hire someone else) | 0.264 | 0.264 |
| P(hire nobody) | 0.368 | 0.368 |
| Credit from hiring someone else, sum_{j>=2} P_j v(j)/v(1) | 0.257 | 0.219 |
| Quality of that hire, credit / 0.264 | 0.971 | 0.829 |
| **Ratio** = 0.368 + credit | **0.624** | **0.587** |
| Ratio, order as in the data | 0.638 | 0.595 |

- **Under random order, P(hire the best) is fixed by the rule.** It is 0.368 for every batch, whatever the values (`tests/test_audit_tools.py`). So "luck in hiring the best" cannot explain the gap.
- **In the real orders it stays close to 1/e:** 0.387 on markets and 0.358 on LLM, both within noise (section 4).
- **The rank weights fall fast:** P_2 = 0.135, P_3 = 0.062, P_4 = 0.031, P_5 = 0.016. The top 5 ranks get 97% of all hires. So the ratio is essentially 0.368 + 0.135·v(2)/v(1) + 0.062·v(3)/v(1) + ...
- **What 1/e corresponds to:** a batch where everyone but the best is worth about 0. Real batches are far from that.

## 2. Batch shape and what explains the batch-to-batch variation

Means over batches (`batch_features.csv`):

| | Markets | LLM |
|---|---|---|
| candidates within 90% of the best | 8.5 | 1.9 |
| candidates within 95% of the best | 4.5 | 1.5 |
| gap between best and second, 1 − v(2)/v(1) | 0.016 | 0.112 |
| mean / max | 0.52 | 0.11 |
| Hill tail index (top 10%) | 14.6 | 2.9 |
| share of batches with a tied maximum | 0.7% | 8.5% |
| batch ratio: mean, sd, range | 0.624, 0.004, 0.606 to 0.631 | 0.587, 0.024, 0.505 to 0.628 |

- On LLM the tied maximum is the 1,024-token cap.

**Regression** of the batch ratio on standardized features (OLS, bootstrap over batches; `regression.csv`):

| | Markets | LLM |
|---|---|---|
| R², all five features | 0.89 | 0.94 |
| R², top-two gap alone | 0.79 | 0.88 |
| R², within-90% count alone | 0.37 | 0.56 |
| R², mean/max alone | 0.11 | 0.36 |
| R², Hill index alone | 0.03 | 0.02 |
| change per +1 sd of the top-two gap | −0.0030 [−0.0031, −0.0029] | −0.0171 [−0.0175, −0.0166] |

- **The top-two gap carries almost all the signal.** That is what section 1 predicts, since P_2 is the largest weight after P_1.
- **The tail index adds little once the gap is known.**
- **Markets batches barely vary** (sd 0.004). Their ratio is pinned near the 0.632 ceiling.

## 3. Synthetic comparison: where real data sits

Dynkin on i.i.d. draws, 4,000 batches per family (`synthetic.csv`, figure `fig_synthetic.png`):

| family | n = 100 | n = 500 |
|---|---|---|
| Uniform(0, 1) | 0.627 | 0.631 |
| **pooled market values, resampled** | **0.624** | 0.630 |
| LogNormal σ = 0.25 | 0.601 | 0.606 |
| LogNormal σ = 0.5 | 0.575 | 0.583 |
| Exponential | 0.568 | 0.582 |
| **pooled LLM values, resampled** | 0.565 | **0.586** |
| Pareto α = 5 | 0.573 | 0.573 |
| LogNormal σ = 1 | 0.535 | 0.548 |
| Pareto α = 3 | 0.545 | 0.545 |
| Pareto α = 2 | 0.519 | 0.518 |
| LogNormal σ = 2 | 0.487 | 0.501 |
| Pareto α = 1.1 | 0.477 | 0.478 |

- **Real markets match** i.i.d. resampling of their pooled values at n = 100 (0.624 vs 0.624) and sit next to Uniform. Popularity scores are percentiles bounded at 100, so near-uniform makes sense.
- **Real LLM matches** resampling of its pooled values at n = 500 (0.587 vs 0.586), between Exponential and LogNormal σ = 0.5.
- **Even very heavy tails stay far above 1/e.** Pareto with α = 1.1, where one value usually dominates, still gives 0.48. Getting to 1/e takes an adversarial batch, not merely a heavy-tailed one.
- **In the figure, every family and every real batch falls on one curve** of ratio against top-two gap.

## 4. Arrival order

Order as in the data minus the random-order expectation, paired, bootstrap over batches with each batch's seeds kept together (`order.csv`):

| | ratio of sums | mean per-batch ratio | P(hire the best) |
|---|---|---|---|
| Markets | +0.014 [−0.026, +0.055] | +0.014 [−0.026, +0.056] | +0.019 [−0.023, +0.066] |
| LLM (real time order) | +0.005 [−0.023, +0.034] | +0.008 [−0.021, +0.036] | −0.010 [−0.039, +0.019] |

- **Every difference is within noise.**
- **Arrival time and value are unrelated within a batch:** mean Spearman correlation 0.002 (LLM) and 0.002 (markets).
- **Shuffling the LLM batches changes nothing detectable,** so time-of-day patterns within an hour don't matter here.
- **One realized order is noisy:** the order-as-in-data ratio has a batch-level sd of about 0.45. That is why single-run numbers move so much (Task 0).

## 5. Hiring nobody, and batch size

- **P(hire nobody) = τ = 0.368 for every n** under random order (exact). In the real orders, 35.4% of batches end with nobody hired on both datasets, matching this.
- **This is what caps the ratio at 0.632,** and it is the lever Task 1 found: a smaller cutoff loses less to empty batches.

**Random subsamples of the seed-0 batches** (200 per batch and size; `by_n.csv`, figure `fig_by_n.png`):

| n | Markets ratio | Markets quality given a hire | LLM ratio | LLM quality given a hire |
|---|---|---|---|---|
| 5 | 0.548 | 0.87 | 0.462 | 0.73 |
| 10 | 0.578 | 0.91 | 0.485 | 0.77 |
| 25 | 0.606 | 0.96 | 0.532 | 0.84 |
| 50 | 0.618 | 0.98 | 0.555 | 0.88 |
| 100 | 0.624 | 0.99 | 0.566 | 0.90 |
| 250 | | | 0.577 | 0.91 |
| 500 | | | 0.588 | 0.93 |

- **Bigger batches have more candidates near the top,** so the ratio rises with n.
- **Batch size is not the main reason, though.** Even 5-candidate subsamples score 0.46 to 0.55, far above 1/e.

## Factors ranked by size

Gap above 1/e: markets +0.256, LLM +0.219.

1. **The metric.** The value ratio credits hiring a non-best candidate, and P(hire the best) stays at 1/e. This is the whole gap by the identity in section 1: +0.256 markets, +0.219 LLM.
2. **Near-ties at the top: how close ranks 2 to 5 are to the best.** This sets how much of that credit is earned: 97% on markets, 83% on LLM. The top-two gap alone explains 79 to 88% of the variation across batches, and it is why markets beat LLM by 0.04.
3. **The shape of the marginal value distribution** (light upper tail). I.i.d. resampling of each dataset's pooled values reproduces the averages to 0.001, so batch construction adds nothing beyond the distribution.
4. **Batch size.** From n = 5 to the real n, the ratio grows by 0.077 (markets) and 0.126 (LLM). This works through factor 2.
5. **Arrival order.** Within noise: +0.014 and +0.005, intervals contain 0.

**Hiring nobody** costs a fixed 0.368 at the 1/e cutoff. It doesn't explain why the ratio sits above 1/e, but it is why the ratio stops at 0.632, and it is the part a smaller cutoff recovers (Task 1).

## How confident we are

- **High.** Sections 1 and 5 are exact identities checked against the exact evaluator. The synthetic match and the regression agree. The order test has 10 seeds and is paired.
- **What is measured, not proved:** that real values behave like i.i.d. draws from their pooled distribution. That holds for these batch averages, not necessarily for every batch.

## What would change the conclusion

- **Batches with one dominant value** (a large top-two gap) would pull the ratio toward 1/e. In the synthetic families nothing below 0.48 appears without adversarial construction.
- **A real correlation between arrival time and value** would make order matter. That is untested on Manifold beyond the given order, and absent on LLM.
- **A different objective.** The papers' guarantee for best-hire probability is matched exactly by the data; only the value ratio is high.

## Feeds into Task 4

The identity ratio = P_1 + sum_{j>=2} P_j v(j)/v(1), with known weights P_j, is a direct route to instance-dependent bounds: ratio ≥ (1 − δ)·sum_{j<=k} P_j, where k is the number of candidates within (1 − δ) of the best.
