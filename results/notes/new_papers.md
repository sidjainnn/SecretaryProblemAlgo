# Two new papers: Chen and Tang (arXiv 2612.14669) and Balkanski et al. (arXiv 2612.13514)

## Paragraph for Cameron

Two December 2026 papers settle the robustness-consistency trade-off for P(hire the best) in a model next to ours:
- **The model:** a perfectly consistent algorithm must hire the best candidate with probability 1 when the predictions are correct.
- **Chen and Tang:** the best robustness is exactly S\* ≈ 0.30607644, the value of a "sentinel" optimal stopping problem. This holds with two predictions (for the top two values), and the same constant is reached by Balkanski et al.'s TopTwo (they prove 0.306).
  - With one prediction, the answer is W\* = (1 + e⁻²)/4 ≈ 0.284.
  - For deterministic algorithms, the answer is 1/4.
- **What we did:** implemented all of these as plug-ins and checked them through our gate runner (exact evaluation for n ≤ 7).
- **The adversary's result:** a worst-case search on P(best), not told the answer, finds 0.306076 for both two-prediction rules at n = 3, 4, 5. The structure it finds is the sentinel one: the top prediction is exact, and the best candidate is above every prediction.
- **The LP check:** we resolved Balkanski et al.'s hard-family LP ourselves and recomputed their dual certificate. It gives 0.30697 at n = 500, which confirms their "< 0.307".
  - In continuous time, the same dual weights give 0.3060768. So their bound is essentially Chen and Tang's S\*, and the gap to 0.307 comes from finite n.
- **How this relates to our setting:**
  - Their error is ε_k (only the top-k predictions need to be right), not our max-error ε.
  - Their objective is P(best), not value. On value, the rules we tested were never found below their claimed bounds: the adversary-found worst ratios at n = 3 to 5 are all above the claims.
  - FY and Algorithm 1 have worst-case P(best) equal to 0, because they guarantee value only.
- **Our Task 4 result 3 is close to Balkanski et al.'s LP framework.** Both take the Buchbinder-Jain-Singh LP over (arrival position, relative rank) states and add a guarantee constraint:
  - **Theirs:** maximize robustness subject to consistency, with predictions entering through instance types.
  - **Ours:** maximize the near-best-class guarantee subject to a worst-case floor, with no predictions.
  - So any claim that result 3 is new must cite their paper and be stated narrowly (the near-best class C(k, δ) objective with a floor), not as "LP with a robustness constraint".

## What is where

| item | file |
|---|---|
| plug-ins | `secretary/algorithms/toptwo.py`, `secretary/algorithms/chen_tang.py` |
| ε_k (Chen-Tang Def. 2.4) | `Instance.eps_k` in `secretary/core.py` |
| P(best) adversary objective, memoized exact evaluator `exact_dp` | `secretary/adversary.py` |
| gates PBR (P(best) ≥ claim, exact, n = 2..7) and WCP (P(best) worst-case search) | `secretary/check.py` |
| every ambiguity and how it was resolved | `results/new_papers/AUDIT.md` |
| one-command experiment | `experiments/new_papers/run.py` (seed 2612, 23 min) |
| LP / Bellman upper-bound check | `experiments/new_papers/lp_upper_bound.py` |
| gate outputs | `results/new_papers/gates/*.txt` |
| tests | `tests/test_new_papers.py` |

## Labels used below

- **Proven:** a theorem in one of the papers.
- **Recomputed:** we evaluated the paper's own formula numerically.
- **Adversary-found:** the worst instance our search found. This is an upper estimate of the true worst case. It can refute a claim but never prove one.
- **MC average:** Monte Carlo on random instances, with a 95% CI.

## 1. Worst-case P(hire the best)

**How these numbers were found:**
- The search is exact (memoized evaluator). A log-error below 0.1 is snapped to an exact prediction, because the worst cases sit on the measure-zero set where some predictions are exactly right.
- Budget: 150 random starts and 4 Nelder-Mead polishes, seed 2612 + 97n (`worst_case.csv`).

| rule | claim (proven) | n = 3 | n = 4 | n = 5 |
|---|---|---|---|---|
| TopTwo | 0.306 | 0.306076 | 0.306076 | 0.306076 |
| Chen-Tang two predictions (Alg. 2) | S\* = 0.3060764 | 0.306076 | 0.306076 | 0.306076 |
| Chen-Tang single prediction (Alg. 3) | W\* = 0.2838 | 0.2888 | 0.2888 | 0.2865 |
| Chen-Tang deterministic (Alg. 4) | 1/4 | 0.3333 | 0.2500 | 0.3000 |
| Dynkin | 1/e | 0.3902 | 0.3769 | 0.3719 |
| ordinal class rule (Task 4, k = 5, δ = 0.05, floor 0.30) | 0.30 | 0.5000 | 0.4583 | 0.4333 |
| FY, FY refined, Algorithm 1 (ROSP), blind trust, all smooth variants | none | 0 | 0 | 0 |

**Notes on these results:**
- **The two-prediction rules hit their worst case already at n = 3.** In the paper's analysis the sentinel success p_m is lowest at m = 1, the case of one candidate above every prediction.
- **TopTwo and Chen-Tang have the same worst case to 8 digits.** TopTwo's minimum over m is S_5(τH) = 0.3060764332, which is 8e-9 below Chen-Tang's 0.3060764416, and above the 0.306 that TopTwo claims. Our search reports 6 digits and cannot tell these apart.
- **Our recomputation of p_m (m ≤ 300, `sentinel.csv`):**
  - Chen-Tang's minimum is at m = 1.
  - TopTwo's τH has its minimum at m = 5, and agrees with Chen-Tang's thresholds to about 1e-7 for j ≤ 9.
- **The deterministic rule's tight 1/4 shows up at n = 4,** as Theorem 2.7 says it must at small n.
- **Snapping is essential.** Without it (`snap = 0`), the search finds 0.3073 for TopTwo and 0.3137 for Algorithm 2. It cannot reach the exact-prediction set.
- **Ordinal class rule and Dynkin:** the values above 0.3 at small n are small-n effects. The ordinal class rule's floor is a proven constraint of the LP at each n.

## 2. Worst-case value ratio E[ALG]/v\*

These are adversary-found at n = 3, 4, 5, with the same budget as above.

| rule | claim | n = 3 | n = 4 | n = 5 |
|---|---|---|---|---|
| TopTwo | 0.306 (from P(best)) | 0.3438 | 0.3074 | 0.3073 |
| Chen-Tang two / two smooth | 0.306 | 0.3284 / 0.3284 | 0.3284 / 0.3284 | 0.3274 / 0.3284 |
| Chen-Tang single / single smooth | 0.284 | 0.2959 / 0.2959 | 0.2894 / 0.2894 | 0.2899 / 0.2865 |
| Chen-Tang det / det smooth | 0.25 | 0.3333 / 0.2500 | 0.3333 / 0.2500 | 0.3000 / 0.3000 |
| FY / FY refined | 0.215 | 0.2150 / 0.2150 | 0.2150 / 0.2150 | 0.2178 / 0.2150 |
| Algorithm 1 (ROSP) | 0.221 | 0.2278 | 0.2278 | 0.2222 |
| Dynkin | 1/e | 0.3902 | 0.3769 | 0.3719 |
| ordinal class rule | 0.30 | 0.5000 | 0.4583 | 0.4333 |

**Notes on these results:**
- **No rule was found below its claim.**
- **P(best) always bounds the value ratio from below,** because E[ALG]/v\* ≥ P(hire the best). So the P(best) robustness of the new rules carries over to value, and they beat FY (0.215) and Algorithm 1 (0.221) on worst-case value too.
- **The price is consistency in our sense.** The new rules are consistent only when the top-1 or top-2 predictions are exactly right. Their smooth versions give max{r, (1 − ε_k)/(1 + ε_k)}, and the results for ε_k are in section 3.

## 3. Curves against ε

**Adversary-found worst ratio in narrow ε bands** (n = 4, `eps_curve.csv`, `fig_eps_curve.png`):
- For each smooth rule, we searched in bands of its own error measure:
  - ε₂ for Chen-Tang two smooth;
  - ε₁ for single smooth, det smooth and FY refined.
- **Not one point fell below the claimed max{r, (1 − ε)/(1 + ε)}.** The smooth version of Algorithm 2 never went below max{0.306, (1 − ε₂)/(1 + ε₂)}.
- Several points are tight:
  - single smooth sits on (1 − ε₁)/(1 + ε₁) for ε₁ ≤ 0.5, and det smooth for ε₁ ≤ 0.6;
  - det smooth reaches 0.25 exactly at ε₁ = 0.6;
  - FY refined reaches 0.2151 at ε₁ = 0.65.

**Monte Carlo AVERAGES** on `random_error` instances, n = 20 (`mc_eps.csv`, `fig_mc_eps.png`):
- Sample: 20 instances × 500 arrival draws per point. The CIs are over these 10000 runs, so they do not capture instance-to-instance variation.

| rule | ε = 0 | ε = 0.1 | ε = 0.5 | ε = 1.0 | ε = 2.0 |
|---|---|---|---|---|---|
| Chen-Tang two (non-smooth) | 1.000 | 0.662 ± 0.009 | 0.631 ± 0.009 | 0.563 ± 0.009 | 0.523 ± 0.010 |
| Chen-Tang two smooth | 1.000 | 1.000 | 0.951 ± 0.002 | 0.584 ± 0.009 | 0.511 ± 0.010 |
| TopTwo | 1.000 | 0.668 ± 0.009 | 0.625 ± 0.009 | 0.519 ± 0.010 | 0.468 ± 0.010 |
| FY | 1.000 | 1.000 | 0.951 ± 0.002 | 0.586 ± 0.008 | 0.575 ± 0.009 |
| Algorithm 1 (ROSP) | 1.000 | 1.000 | 0.951 ± 0.002 | 0.540 ± 0.008 | 0.519 ± 0.008 |
| Dynkin | 0.546 | 0.535 | 0.541 | 0.542 | 0.543 |
| ordinal class rule | 0.729 | 0.690 | 0.705 | 0.714 | 0.721 |

**Notes on these averages:**
- **The non-smooth rules fall to about 0.66 as soon as ε > 0.** They need exactly correct predictions, and with any noise they behave like a secretary rule. This is not a defect of the papers, whose model has exact predictions. It does mean the smooth versions are the ones to compare against FY and Algorithm 1.
- **On these random instances the smooth versions match FY up to ε = 0.5, and lie between FY and Algorithm 1 beyond that.**

## 4. Which error measure each rule switches on

| rule | it leaves the prediction-following path when | measure in its guarantee |
|---|---|---|
| FY (Learned Dynkin) | any arrival has \|1 − v̂/v\| > θ | ε (max over all) |
| FY refined | as FY, Sec. 6.1 version | ε₁ |
| Algorithm 1 (Karisani et al.) | any arrival has \|1 − v̂/v\| > θ | ε |
| TopTwo | ı1 or ı2 is not where predicted, or an arrival beats v̂(ı1) (ordinal comparisons only) | exact top-2 (ε₂ = 0 for consistency) |
| Chen-Tang two (Alg. 2) | candidate 1 or 2 has v ≠ v̂, or any arrival exceeds v̂₂ | ε₂ = 0 for consistency |
| Chen-Tang two smooth (Alg. 5) | candidate 1 or 2 is outside [L_j, U_j], or any arrival exceeds U₂ | ε₂ |
| Chen-Tang single / single smooth / det / det smooth | candidate 1 wrong (or outside [L₁, U₁]), or any arrival exceeds v̂₁ (U₁) | ε₁ |
| Dynkin, ordinal class rule | never use predictions | none |

**The difference that matters for Track B:**
- FY and Algorithm 1 switch on an error anywhere, even in a candidate far below î.
- The Chen-Tang rules ignore errors in candidates that stay below v̂₂ (or U₂). This is exactly the "only errors that could matter" idea from Track B, with a proven floor of 0.306.
- So for Track B, the Chen-Tang smooth rule is a ready-made baseline. Any new switching rule should be compared against it.

## 5. Upper bound 0.307 (Balkanski et al.) checked with LP tools

**Why a new LP was needed:** our Task 4 LP (`class_lp`) has no prediction model, so we built the Table 2 LP of Balkanski et al. on their hard family (k = 1..25 candidates above every prediction, everyone else exact). It is in `lp_upper_bound.py`, solved with HiGHS (`lp_upper_bound.json`).

**What we recomputed:**

| | n = 26 | n = 50 | n = 100 | n = 150 | n = 500 |
|---|---|---|---|---|---|
| primal optimum (best robustness of any 1-consistent rule on the family) | 0.32310 | 0.31497 | 0.31052 | 0.30904 | not solved |
| their dual certificate (λ to 3 decimals) | 0.32404 | 0.31520 | 0.31058 | 0.30906 | **0.30697** |

- **The certificate is valid:** it is always at least the primal optimum (weak duality), and at n = 500 it is below 0.307, as claimed.
- **The LP's own dual weights match theirs.** They put mass on k ∈ {1, 4, 5, 11, 12, 24, 25}, the same support as their λ and as Chen-Tang's least-favourable prior.
- **Continuous-time limit, Chen-Tang eq. (10) (Bellman value of the sentinel problem):**
  - Their prior gives 0.30607644179 on a 200001-point grid. The paper reports < 0.30607644165. Our grid has error around 1e-10, so we confirm the value to about 1e-9, not to the paper's last digit.
  - Balkanski et al.'s λ gives 0.3060768.
- **So the two papers agree:** the robustness limit is about 0.3060764, and 0.307 is the finite-n (n = 500) version of the same bound.
- **What this does and does not show:** this is a recomputation of the papers' own certificates, not an independent proof.

## Caveats

- **The adversary works only at n ≤ 5,** because the exact objective is used inside the search. Larger n is covered only by the papers' proofs and the p_m recomputation.
- **Shared files were edited, additively only.** Two gates were added to `secretary/check.py`, and `exact` there falls back to `exact_dp` when enumeration is too expensive. Seven imports and a `new_papers()` helper were added to `secretary/algorithms/__init__.py`. Neither file is in this task's ownership list, so please review both.
- **Not implemented:** Balkanski et al.'s max-value algorithm (Section 5) and PosPred (Section 6). They use other prediction models.
