# Task 0: audit of the Meeting 4 real-data numbers

Reproduce:
- `.venv/bin/python experiments/task0/reproduce_slides.py 0 20`: the original script, seeds 0 to 20.
- `.venv/bin/python experiments/task0/run_audit.py`: the official numbers and the fixed-batch analysis.

Outputs are in `results/task0/`.

## Verdict for the deck

| slide number | slide | official (seeds 0 to 9, ratio of sums, mean [95% CI]) | still stands? |
|---|---|---|---|
| Markets, Dynkin | 0.63 | 0.64 [0.60, 0.68] | yes |
| Markets, prophet | 0.47 | 0.49 [0.46, 0.52] | yes (+0.02) |
| Markets, blind trust | 0.73 | 0.73 [0.72, 0.74] | yes |
| Markets, Algorithm 1 | 0.66 | 0.66 [0.62, 0.71] | yes |
| **LLM, Dynkin** | **0.64** | **0.59 [0.57, 0.61]** | **no (-0.05)** |
| LLM, prophet | 0.47 | 0.48 [0.45, 0.52] | yes |
| LLM, blind trust | 0.24 | 0.24 [0.22, 0.25] | yes |
| **LLM, Algorithm 1** | **0.67** | **0.61 [0.58, 0.64]** | **no (-0.06)** |
| Random pick (markets / LLM) | 0.52 / 0.11 | 0.52 / 0.11 (exact, Meeting 4 batches) | yes |

The qualitative story is unchanged:
- Algorithm 1 is above Dynkin on both datasets, in every one of the 10 seeds.
- Blind trust is best on markets and worst on LLM.
- Prophet is below 1/2.

## 1. Reproduction

**The code.** `secretary_batches.py` is byte-identical in the repo and in `Musco/`. It hasn't been diffed against the Nov 15 version yet, because that file hasn't been sent. The other 3 runs were made in a separate chat, and their seeds were not recorded.

**Seed 0** of the committed script reproduces the Meeting 4 workbooks exactly, including the PDF's "share of batches with ratio 0" table (41%, 56%, 39%; 32%, 60%, 25%).

**Seeds 0 to 3** (the most likely reading of "4 runs"), ratio of sums:

| | Dynkin | prophet | blind trust | Algorithm 1 |
|---|---|---|---|---|
| Markets, seeds 0 to 3 | 0.632 | 0.473 | 0.732 | 0.658 |
| Markets, slide | 0.63 | 0.47 | 0.73 | 0.66 |
| LLM, seeds 0 to 3 | 0.587 | 0.478 | 0.226 | 0.609 |
| LLM, slide | 0.64 | 0.47 | 0.24 | 0.67 |

**Seeds 0 to 20, searching every set of 4 (5,985 sets):**
- **Markets:** seeds 0 to 3 are the closest of all 5,985 sets, within 0.003 on every number. Three other sets also round to the slide values. The market row is almost certainly seeds 0 to 3 of this code.
- **LLM:** no set of 4 seeds reproduces the slide row; the closest misses by 0.010.
  - The slide's Dynkin (0.64) and Algorithm 1 (0.67) values are 2.5 and 3.0 standard errors above the mean of a 4-seed average.
  - The LLM slide row was probably made with different code or a different data sample in the other chat.
  - The Nov 15 diff may explain it.
- Finding a matching set by searching thousands of combinations would be weak evidence anyway. Here no set matches.

## 2. What the slide numbers measure

**The slide metric is the ratio of sums:** (total value hired over all test batches) ÷ (sum of the batch maxima). Each batch is run once, with one arrival order. The two other metrics:
- **Mean of per-batch ratios:** the average over batches of (value hired ÷ batch maximum). Here it is within 0.01 of the ratio of sums everywhere except LLM prophet (0.43 vs 0.48).
- **Best-hire probability:** the share of batches where the algorithm hires the batch's best candidate.

| official, seeds 0 to 9 | ratio of sums | mean per-batch ratio | best-hire probability |
|---|---|---|---|
| Markets, Dynkin | 0.638 | 0.638 | 0.387 |
| Markets, Algorithm 1 | 0.662 | 0.662 | 0.343 |
| Markets, blind trust | 0.730 | 0.730 | 0.033 |
| Markets, prophet | 0.491 | 0.485 | 0.419 |
| LLM, Dynkin | 0.590 | 0.594 | 0.358 |
| LLM, Algorithm 1 | 0.614 | 0.619 | 0.346 |
| LLM, blind trust | 0.236 | 0.241 | 0.004 |
| LLM, prophet | 0.483 | 0.432 | 0.357 |

**How this relates to the papers:**
- **What the papers bound.** Their competitive ratio is a minimum over all instances of E[value hired] / best value, where E is over random arrival order. It is a guarantee for the worst possible batch.
- **What the slides measure.** They average over real batches, not the worst one, and each batch uses a single arrival order rather than the expectation over orders.
- **So the two can differ a lot.** The slide numbers can sit far above 1/e or 0.221 without contradicting anything: those bounds are only promised for the worst batch.
- **Best-hire probability** is the quantity Dynkin's 1/e is classically about. On real data Dynkin's is 0.36 to 0.39, right at 1/e, as random-order theory predicts.

## 3. Line-by-line check against the papers

**No bugs that change any number.**
- **Dynkin** (`secretary_batches.py:121`):
  - Continuous-time cutoff: it rejects arrivals at t ≤ 1/e, then hires the first one strictly better than everything seen so far.
  - A batch where nobody is hired counts as 0.
  - This matches Dynkin's rule in the continuous model.
- **Algorithm 1** (`:137`):
  - Uses θ = 0.63, τ = 0.33, γ = 0.34, δ = 0.66 (the ROSP preset).
  - The switch check runs before the hire check, so if î's own error exceeds θ it triggers the switch on arrival, and γ applies because t_î = t_M.
  - In prediction mode it hires î when î arrives.
  - In secretary mode it hires the first arrival after τ that beats everything seen; for î that is with probability γ if î triggered the switch, else δ.
  - The coin flips are computed as exact expected values, not sampled.
  - This matches the paper's pseudocode, and the simulator's Karisani plug-in gives identical values (tested in `tests/test_realdata.py`).
- **Blind trust:** hires argmax of the predictions exactly once, whatever its arrival time.
  - Its best-hire probability of 0% in seed 0 is chance, not a bug: across seeds it is 3.3% (markets) and 0.4% (LLM).
- **Prophet:** a single pooled threshold, the median of the training-batch maxima. This is the version Prof. Musco rejected; Task 2 replaces it. Two artifacts to be aware of:
  - **LLM:** generated tokens are capped near 1,024. 17 of the 48 training-hour maxima are exactly 1,024, so the threshold is 1,024.0000005, set by the tie-breaking jitter. A 1,024-token request then passes only when its own 1e-6 jitter is large enough, so the LLM prophet number partly depends on random tie-breaking.
  - **Markets:** the threshold is 98.4 on a 0 to 100 scale.

## 4. Leakage

**None found.**
- **LLM predictor:** LightGBM is trained only on requests in the first 2 days (`is_train`). Its features (prompt length, hour, weekday) are all known at arrival. Test hours are all after day 2, and a batch never straddles the split.
- **Manifold predictor:** the third-party model card says the 56,000 markets were split chronologically: train, tuning and calibration, then a 10,000-row future test (June 2025 to Feb 2026). Every row we use is from that future test set. Inputs are question text, type, timing and creator history only.
- **Prophet threshold:** history batches only.
  - Markets: cohorts 2025-Q2 and Q3, strictly before the test cohorts 2025-Q4 and 2026-Q1.
  - LLM: the first 48 hours.
- **A value-definition note, not leakage:** Manifold popularity is a percentile within its creation quarter and market family. A market's value therefore depends on other markets in the same quarter, including later ones. It also bounds batch maxima near 100, which raises every ratio (random pick already gets 0.52).

## 5. Batches

**Markets:** 100 markets per batch, in random arrival order (the times are uniform draws; real creation times are not in the file).
- Batches per cohort: Q2 12, Q3 32 (history); Q4 34, Q1 20 (test, 54 batches).
- Dropped as remainders after splitting into groups of 100: 14, 33, 81 and 72 markets.
- 975 of the 10,000 values tie with another value. Ties are broken by a 1e-6 jitter, and no test batch has a tied maximum.

**LLM:** 500 requests per hour, sampled from a 1% sample of the trace, kept in real time order.
- All 168 hours had at least 500 sampled requests (min 712), so no hour was dropped: 48 training hours, 120 test hours.
- 14 of 120 test batches have a tied maximum (mostly at the 1,024 cap). There the jitter decides which candidate counts as "the best", which affects best-hire probability but not the value ratios.

## 6. Noise, and the numbers to use from now on

**Two sources of variation:**
- **Arrival order.** With the Meeting 4 batches fixed (data seed 0), giving every batch one fresh random order moves the ratio of sums by a standard deviation of:
  - 0.064 (markets, Dynkin), 0.062 (markets, Algorithm 1);
  - 0.042 (LLM, Dynkin), 0.040 (LLM, Algorithm 1).
  - This is the "±0.05" seen between runs.
- **Data sample.** On LLM a new seed also redraws which requests are sampled, and the real-time order is kept. The seed-to-seed spread there (sd 0.04) is the same size as the arrival-order spread.

**Lower-noise numbers:** E[value] over random arrival orders for each batch, then the ratio of sums, on the fixed Meeting 4 batches. Exact for Dynkin, blind trust and prophet; 1,000 orders for Algorithm 1.

| fixed batches, expected over random orders | Dynkin | Algorithm 1 | blind trust | prophet |
|---|---|---|---|---|
| Markets | 0.624 | 0.663 | 0.716 | 0.451 |
| LLM | 0.586 | 0.612 | 0.190 | 0.447 |

- The Algorithm 1 Monte Carlo error is below 0.002.
- The LLM random-order values match the 10-seed real-order means (0.590 and 0.614). So real time order does not visibly change these averages; Task 3 tests this directly.

**Algorithm 1 minus Dynkin** (paired across the same batches):
- Expected over random orders, paired bootstrap over batches:
  - Markets: +0.039 [0.034, 0.043]
  - LLM: +0.025 [0.023, 0.028]
- Across seeds 0 to 9, original script: +0.023 [0.013, 0.034] on both datasets. The difference is positive in every seed.
- **The gain is real but small,** about the size of one seed's arrival-order noise. A single run can't show it; paired comparisons can.
- On markets, Algorithm 1 has a slightly lower best-hire probability than Dynkin (-0.018 [-0.023, -0.013]). That fits Task 1's hypothesis that the gain comes from its earlier cutoff (τ = 0.33): it hires someone more often, and the best a little less often.

**Reproducibility:** the frozen batches are in `data/frozen/*_dataseed0.csv`, which is gitignored. Their SHA-256, the seeds (data seed 0, order seed 2026, official seeds 0 to 9) and the batch statistics are in `results/task0/meta.json`.

## 7. Sanity tests on synthetic data
- **Dynkin best-hire probability:** i.i.d. values, random order, n = 100, 20,000 orders: 0.371 ± 0.007, against 1/e = 0.368.
  - Gate 1 matches the exact finite-n formula.
  - The new exact cutoff formula (`evaluate.cutoff_rank_probs`) matches the exact evaluator for n ≤ 7 and τ ∈ {0.1, 0.33, 1/e, 0.6} (`tests/test_audit_tools.py`).
- **Algorithm 1:** no instance falls below 0.221 (gate 3, exact for n ≤ 7). The worst-case search finds 0.2222 on its own (gate 5). All 75 tests in gates 1, 3 and 5 pass.

## How confident we are, and what would change the conclusion
- **Markets: high confidence.** The slide row is reproduced by seeds 0 to 3, and the official 10-seed numbers agree within 0.01 (prophet within 0.02).
- **LLM: high confidence that the slide's Dynkin and Algorithm 1 values are not what this code produces.** We don't know why. If the Nov 15 version of the script differs in the LLM part (sampling, predictor or batching), the slide row may be right for that version, and this audit would then compare two versions of the experiment rather than find an error.
- **Two items open:** the Nov 15 diff, and the LLM prophet tie artifact (replaced in Task 2).
