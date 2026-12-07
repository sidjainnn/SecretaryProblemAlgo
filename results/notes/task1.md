# Task 1: why does Algorithm 1 beat Dynkin on real data?

Reproduce with `.venv/bin/python experiments/task1/run_ablation.py`, which covers seeds 0 to 9. It takes about 14 minutes. Outputs are in `results/task1/`, and the figure is `fig_cutoff_sweep.png` (redraw it with `experiments/task1/fig_cutoff_sweep.py`).

**Setup:**
- **Batches:** the Meeting 4 batches for data seeds 0 to 9: 54 market batches and 120 LLM batches per seed.
- **Predictors:** the provided Manifold predictions and the Meeting 4 LightGBM.
- **Scoring:** each batch is scored as the expectation over random arrival orders. The cutoff rules are computed exactly by rank. The other variants use 300 random orders per batch (1,000 for seed 0), and every variant sees the same orders.
- **Order as in the data:** also reported. For LLM this is real time order.
- **Comparisons:** every difference is paired over the same batches and seeds, with a 95% interval from a bootstrap over batches.

## Answer in one paragraph

Algorithm 1 beats Dynkin almost entirely because its observation period is shorter. It stops only observing at τ = 0.33 instead of 1/e = 0.368.
- **Why that matters:** a cutoff rule hires nobody when the best candidate arrives before the cutoff, which happens with probability τ. So it hires someone with probability exactly 1 − τ: 0.67 instead of 0.63.
- **Real data makes this the whole story.** When these rules do hire, the person they hire is almost as good as the best: 0.99 of the best on markets and 0.92 on LLM. So the value ratio is close to 1 − τ, and an earlier cutoff that hires more often wins.
- **What doesn't matter:**
  - Algorithm 1 is in secretary mode almost immediately (median switch time 0.003 on LLM, 0.03 on markets).
  - Its coin flips on î cost a little.
  - Its prediction phase adds a little on markets and nothing on LLM.
- **Plain Dynkin does just as well with τ = 0.33,** and does far better with the cutoff tuned on history batches (0.07 for markets, 0.12 for LLM).

## 1. Is the gain real?

Algorithm 1 minus Dynkin (cutoff 1/e), paired over batches and seeds 0 to 9:

| | ratio of sums | mean per-batch ratio | best-hire probability |
|---|---|---|---|
| Markets, expected over random orders | +0.036 [0.033, 0.038] | +0.036 [0.033, 0.038] | -0.019 [-0.022, -0.017] |
| Markets, order as in data | +0.023 [0.008, 0.040] | +0.024 [0.008, 0.040] | -0.045 [-0.071, -0.019] |
| LLM, expected over random orders | +0.027 [0.026, 0.028] | +0.027 [0.026, 0.028] | -0.002 [-0.004, -0.001] |
| LLM, real time order | +0.024 [0.013, 0.036] | +0.024 [0.014, 0.037] | -0.013 [-0.028, +0.004] |

- **Yes, it is real.** Every interval for the value ratios excludes 0.
- **It is small,** about 0.03. A single run can't show it, because one arrival order moves the ratio of sums by a standard deviation of 0.04 to 0.06 (Task 0).
- **Algorithm 1 hires the very best candidate slightly less often than Dynkin.** It gains value only by hiring someone more often.

## 2. Breaking the gap into parts

Ratio of sums, expected over random orders, seeds 0 to 9:

| component | variants compared | Markets | LLM |
|---|---|---|---|
| Earlier cutoff | Dynkin at 0.33 minus Dynkin at 1/e | +0.0360 [0.0359, 0.0360] | +0.0284 [0.0281, 0.0287] |
| Coin flips on î, pure secretary mode | forced-secretary Algorithm 1 minus Dynkin at 0.33, same orders | -0.0042 [-0.0062, -0.0023] | -0.0004 [-0.0008, -0.0000] |
| Prediction phase and switch timing | Algorithm 1 minus the forced-secretary version | +0.0050 [0.0040, 0.0060] | -0.0006 [-0.0007, -0.0005] |
| **Total** | Algorithm 1 minus Dynkin at 1/e | **+0.0357 [0.0330, 0.0382]** | **+0.0269 [0.0255, 0.0283]** |
| Share explained by the cutoff | | about 100% | about 105% |

- The three parts add up to the total within the Monte Carlo error. The total uses exact Dynkin at 1/e; the parts use Monte Carlo Dynkin at 0.33 on the same orders.
- **The other order gives the same numbers.** Prediction phase without coins (Algorithm 1 with γ = δ = 1, minus Dynkin at 0.33) is +0.0050 on markets and -0.0006 on LLM. Coins inside the full rule (Algorithm 1 minus Algorithm 1 without coins) is -0.0042 and -0.0004. The parts don't interact.
- **The real-order results agree.** Cutoff: +0.026 markets, +0.025 LLM. Coins: -0.003 and -0.001. Prediction phase: +0.001 and -0.001, both within noise.
- **Mean per-batch ratio** gives the same breakdown to 4 decimals.
- **Best-hire probability:** every component is at most 0.02, and the prediction phase lowers it on markets (-0.014).

**Where the small prediction-phase gain on markets comes from** (seed 0, 1,000 random orders per batch):
- **Switching:** Algorithm 1 switches in 95.9% of orders, with median switch time 0.030; only 0.07% of switches happen after τ.
- **Prediction-mode hires:** in the other 4.1% of orders, no bad prediction arrives before î, so it hires î in prediction mode and scores 0.76 there.
- **LLM:** it switches in 99.85% of orders (median switch time 0.0025, never after τ), and hires î in prediction mode in only 0.15% of orders.

## 3. Switch-log splits for Algorithm 1

Seed 0, 1,000 random orders per batch. `ratio_without_switch` = v(î)/v*, the score if the algorithm had stayed in prediction mode and hired î. The numbers are reported as they are, not labelled good or bad.

| dataset | group | share of orders | ratio | ratio_without_switch |
|---|---|---|---|---|
| LLM | switch before τ, trigger not in top 10% | 0.821 | 0.617 | 0.197 |
| LLM | switch before τ, trigger in top 10% | 0.178 | 0.606 | 0.198 |
| LLM | no switch | 0.001 | 0.271 | 0.271 |
| Markets | switch before τ, trigger not in top 10% | 0.945 | 0.659 | 0.715 |
| Markets | switch before τ, trigger in top 10% | 0.013 | 0.497 | 0.740 |
| Markets | switch after τ | 0.001 | 0.66 | 0.62 |
| Markets | no switch | 0.041 | 0.762 | 0.762 |

- **LLM:** after a switch the ratio is about 0.42 higher than hiring î would have been, whoever triggered the switch.
- **Markets:** after a switch the ratio is about 0.06 lower than hiring î would have been (0.24 lower when the trigger is a top-10% market). It matches the Meeting 4 finding that trusting the top prediction scores 0.73 on markets.
- **Shared-schema switch-log rows:** `results/switch_log/real_task1_{markets,llm}.csv`, for the order as in the data, seed 0.

## 4. Sweeping Dynkin's cutoff

Test batches, seeds 0 to 9, exact expectation over random orders (figure: `results/task1/fig_cutoff_sweep.png`):

| τ | Markets value ratio | LLM value ratio | P(hire the best) | P(hire anyone) |
|---|---|---|---|---|
| 0.05 | 0.844 | 0.664 | 0.150 | 0.95 |
| 0.07 | **0.854** | 0.691 | 0.186 | 0.93 |
| 0.12 | 0.838 | **0.712** | 0.254 | 0.88 |
| 0.20 | 0.778 | 0.693 | 0.322 | 0.80 |
| 0.33 | 0.660 | 0.614 | 0.366 | 0.67 |
| 1/e | 0.624 | 0.585 | 0.368 | 0.63 |
| 0.50 | 0.496 | 0.476 | 0.347 | 0.50 |

The two P columns are the same on both datasets, because they depend only on n and τ.

- **Choosing the cutoff without tuning on test data:** I chose τ to maximise the ratio on the history batches (Manifold 2025-Q2 and Q3; the first 48 LLM hours) and report it on the test batches.
  - Markets: τ* = 0.07 gives 0.854 on test, against 0.624 at 1/e.
  - LLM: τ* = 0.12 gives 0.712 on test, against 0.585 at 1/e.
  - The history-chosen τ is within 0.01 of the best τ on test.
- **Ratio ≈ (1 − τ) × quality.** On markets the value ratio follows 1 − τ almost exactly (quality 0.988 at 1/e), until τ is so small that the hire is often not near the best. LLM sits a bit lower (quality 0.92 to 0.93), because batches have fewer near-best requests: on average 1.9 within 90% of the best, against 8.5 on markets.
- **The trade-off this exposes:** a small cutoff gives up the worst case. Dynkin's worst-case guarantee is τ ln(1/τ):

| τ | worst-case guarantee |
|---|---|
| 0.07 | 0.186 |
| 0.12 | 0.254 |
| 1/e | 0.368 |

  The data rewards hiring early, and the worst case punishes it.

## How confident we are
- **High on the main conclusion.** The cutoff explains essentially the whole gap on both datasets, under random orders and in the order as given. It holds across 10 seeds, the intervals are tight, and the breakdown doesn't depend on the order of the parts. The plain arithmetic (P(hire anyone) = 1 − τ, tested exactly in `tests/test_audit_tools.py`) explains why.
- **Medium on the switch-log comparison.** `ratio_without_switch` assumes î is hired with certainty in prediction mode. That is true for Algorithm 1 only if no later candidate triggers a switch before î arrives.

## What would change the conclusion
- **A much better predictor.** With accurate predictions Algorithm 1 would rarely switch and the prediction phase would dominate. The semi-synthetic ladder (Part B report) shows this happens only for noise below about σ = 0.1.
- **Batches with one standout candidate,** where hiring early costs value. There the 1/e cutoff is right, and the 0.33 cutoff would lose a little.
- **Small batches.** With few candidates, P(hire anyone) is still 1 − τ, but the quality of the hire drops (Task 3 measures this against n).
