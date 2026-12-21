# Task 4: guarantees that depend on the instance

**Reproduce:**
- `.venv/bin/python experiments/task4/run_task4.py`: about 10 minutes.
- `experiments/task4/paired.py`, `experiments/task4/certified.py` and `experiments/task4/alg1_by_m.py`.
- Code: `secretary/instance_bounds.py` and the plug-in `secretary/algorithms/ordinal_class.py`.
- Tests: `tests/test_instance_bounds.py` (34 tests).
- Outputs are in `results/task4/`.

**Labels used below:**
- **proved:** a complete argument is given here.
- **proved for each n, solved numerically:** an exact LP whose optimum is computed.
- **proof sketch:** the standard steps are named but not written out.
- **verifier-certified:** numerical, from the case analysis.
- **conjecture.**

The worst-case guarantees are kept next to the new ones throughout.

## Summary

| # | result | label | how much of the Task 3 gap above 1/e it explains |
|---|---|---|---|
| 1 | closed form for S_k = P(cutoff rule hires one of the top k) | proved | (a tool) |
| 2 | tight guarantee of the cutoff rule on C(k, δ), instances with at least k candidates within (1 − δ) of the best | proved | markets 93%, LLM 83% (each batch's own profile) |
| 3 | best guarantee of any **ordinal** rule on C(k, δ), with a worst-case floor, by LP; the rule as a plug-in | proved for each n, solved numerically | (a new rule; see below) |
| 4 | Dynkin's limit on i.i.d. heavy-tailed values, L(α) in closed form, and the tail-adapted cutoff | proof sketch | markets 94%, LLM 80% (from the mean Hill index) |
| 5 | Algorithm 1's guarantee as a function of m, the number of badly wrong predictions | verifier-certified | about 0% |

**The finding that matters most (result 3):**
- **The setup:** an ordinal rule (one that uses only the ranking of the candidates seen so far, not their values or predictions), chosen on history batches only.
- **Its score on test batches:**
  - Markets: **0.954**, against 0.803 for the best single cutoff with the same worst-case floor.
  - LLM: **0.817**, against 0.704.
- **Its worst-case floor is 0.30 on every possible instance.** For comparison, the Task 1 tuned cutoffs only guarantee 0.19 and 0.25.
- **It beats every rule tested so far,** including Algorithm 1 (0.66 / 0.61) and the best prophet rule from Task 2 (0.80 / 0.76). That rule needs fitted value distributions; this one doesn't.

## 1. Probability of hiring one of the top k (proved)

**Setup:**
- Continuous time; arrival times i.i.d. Uniform(0, 1); distinct values, ranked v(1) > v(2) > ...
- The cutoff rule with threshold τ: reject arrivals before τ, then hire the first arrival better than everything seen so far.
- S_k(n, τ) = P(it hires one of the top k).

**Statement.** For 1 <= k < n:

S_k(n, τ) = (1 − τ) − (1 − τ)^k + kτ · sum_{j=k+1}^{n} (1 − τ)^{j−1}/(j − 1) + k(1 − τ)^n / n,

and S_n = 1 − τ. As n → infinity:
- S_k(τ) = (1 − τ) − (1 − τ)^k + kτ · sum_{m>=k} (1 − τ)^m / m.
- P(hire rank j) = τ ∫_τ^1 (1 − t)^{j−1}/t dt.
- At k = 1 this is τ ln(1/τ).

**Proof.**
- Let r be the best rank among candidates arriving before τ. Each candidate arrives before τ independently with probability τ, so r = j with probability τ(1 − τ)^{j−1}, and nobody arrives before τ with probability (1 − τ)^n.
- **r = 1:** nobody is hired.
- **2 <= r <= k:** the rule hires the first later arrival beating rank r, which must be one of ranks 1 to r − 1. All of those arrive after τ, so a hire is certain and it is in the top k.
- **r > k:** the hire is the first post-τ arrival among ranks 1 to r − 1. By symmetry that is uniform over those r − 1 candidates, so it is in the top k with probability k/(r − 1).
- **Nobody before τ:** the first arrival is hired, and it is in the top k with probability k/n.
- Summing the cases gives the formula.
- The limit follows by dominated convergence.

**Checks:**
- Matches the rank integral of Task 0 to 1e-10 for n from 1 to 300 and four values of τ.
- Matches the exact evaluator through that integral.

**Values at n → infinity:**

| τ | S_1 | S_2 | S_3 | S_5 | S_10 | S_∞ = 1 − τ |
|---|---|---|---|---|---|---|
| 1/e | 0.368 | 0.503 | 0.565 | 0.612 | 0.631 | 0.632 |

(`topk_table.csv` has τ = 0.33, 0.2, 0.12 and 0.07 as well.)

**Novelty:** likely folklore. Flag for a literature check (Gusein-Zade 1966 and Frank and Samuels 1980 study optimal top-k rules, not this cutoff rule).

## 2. Tight guarantee on the near-best class (proved)

**Statement.**
- Let C(k, δ) be the instances with at least k candidates worth at least (1 − δ)v*.
- For the cutoff rule: inf over C(k, δ) of E[ALG]/v* = S_1 + (1 − δ)(S_k − S_1).

**Proof.**
- E[ALG]/v* = sum_j P_j v(j)/v(1), and the P_j depend only on n and τ.
- On C(k, δ): v(1)/v(1) = 1, v(j)/v(1) >= 1 − δ for 2 <= j <= k, and v(j)/v(1) >= 0 otherwise. That gives the lower bound.
- It is attained in the limit by one value of 1, k − 1 values just above 1 − δ, and the rest near 0.
- The test checks this tightness with the exact evaluator for n <= 7.

**Best single cutoff for the class** (`class_cutoff.csv`, n → infinity):

| (k, δ) | best τ | guarantee on C(k, δ) | worst case at that τ | guarantee at τ = 1/e |
|---|---|---|---|---|
| (2, 0.1) | 0.306 | 0.497 | 0.362 | 0.490 |
| (5, 0.05) | 0.212 | 0.671 | 0.329 | 0.600 |
| (9, 0.1) | 0.161 | 0.731 | 0.294 | 0.604 |
| (15, 0.05) | 0.118 | 0.812 | 0.252 | 0.619 |

- **This explains Task 1's history-tuned cutoffs.** Many near-best candidates make the optimal cutoff small (0.07 to 0.12), and the price is a lower worst case.

**On real batches** (`real_bounds.csv`):
- Each batch certifies max over k of S_1 + (v(k)/v(1))(S_k − S_1).
- **Markets:** for Dynkin at 1/e the average certified bound is 0.606, against an exact 0.624. That is 93% of the gap above 1/e.
- **LLM:** 0.550 against 0.587, 83%.
- **Using only the count within 90% of the best (δ = 0.1):** 90% on markets, but only 37% on LLM, because LLM batches have just 1.9 such candidates on average.

## 3. Best ordinal rule for the class, with a worst-case floor (proved for each n, solved numerically)

**Setup.** An ordinal rule sees only each arrival's position i and its relative rank s among the arrivals so far, and knows n. Every rule in this repo that ignores predictions is ordinal. For such a rule, E[ALG]/v* = sum_j P(hire rank j) v(j)/v(1), so:
- **(a)** Its worst case over **all** instances is P(hire the best).
- **(b)** Its worst case over C(k, δ) is P(best) + (1 − δ) sum_{j=2..k} P(hire rank j).

**Statement.**
- For each n, the largest guarantee (b) achievable by any ordinal rule subject to (a) >= floor is the optimum of a linear program.
- The LP is the Buchbinder, Jain and Singh LP (IPCO 2010, Math. OR 2014). Its variables are p[i, s] = P(hire the i-th arrival, which has relative rank s), with constraints i p[i, s] <= 1 − sum_{i' < i} p[i', ·].
- The objective uses rank weights (1, 1 − δ, ..., 1 − δ, 0, ...), plus the constraint P(hire the best) >= floor.
- BJS show that these constraints describe exactly the ordinal rules. The optimal rule is: hire the i-th arrival of relative rank s with probability i p[i, s] / (1 − P(hired before i)).
- `OrdinalClassRule(k, delta, floor)` implements it.

**Checks:**
- **Classical values:** n = 100 gives 0.3710. The top-2 objective tends to Gilbert-Mosteller's 0.5736 (0.5796 at n = 100).
- **Gate runner:** G2 (Monte Carlo against exact) and G3 (the claimed worst case holds on every generated instance) pass.
- **The worst-case search finds exactly the LP's worst case** (0.5, 0.417 and 0.4 for n = 3, 4, 5), so the bound is tight.
- **Exact tests:** the class guarantee holds on random class instances and is attained on the extremal instance.
- **On real batches,** the formula, Monte Carlo and the order as in the data agree.

**The trade-off at n = 100** (`frontier.csv`):

| (k, δ) | worst-case floor | best ordinal rule on C(k, δ) | best single cutoff, same floor |
|---|---|---|---|
| (2, 0.1) | 0.35 | 0.556 | 0.497 |
| (5, 0.05) | 0.30 | 0.839 | 0.671 |
| (5, 0.05) | 0.35 | 0.787 | 0.662 |
| (9, 0.1) | 0.30 | 0.894 | 0.730 |
| (9, 0.1) | 0.35 | 0.837 | 0.689 |

- **The LP rule beats the single cutoff at every (k, δ, floor) tried.**
- **Why:** a single cutoff hires nobody with probability τ. The LP rule avoids that by also accepting the second- or third-best-so-far late in the sequence, so it almost always hires (P(hire anyone) = 0.99 on markets).
- **n = 500 gives almost the same values** (for example (9, 0.1) with no floor: 0.896 against 0.900 at n = 100).

**On real data**, with (k, δ) chosen on **history batches only** for each floor:
- Test batches, seeds 0 to 9, exact expectation over random orders.
- Each row is paired against the single cutoff chosen the same way with the same floor (bootstrap over batches; `paired.csv`).

| dataset | floor | chosen (k, δ) | ordinal rule | single cutoff (τ) | difference |
|---|---|---|---|---|---|
| Markets | none | (15, 0.05) | 0.959 | 0.854 (0.07) | +0.105 [0.105, 0.106] |
| Markets | 0.30 | (15, 0) | 0.954 | 0.803 (0.17) | +0.151 [0.151, 0.151] |
| Markets | 0.35 | (25, 0) | 0.918 | 0.725 (0.26) | +0.193 [0.192, 0.193] |
| LLM | none | (9, 0.2) | 0.820 | 0.712 (0.12) | +0.108 [0.107, 0.110] |
| LLM | 0.30 | (9, 0) | 0.817 | 0.704 (0.17) | +0.113 [0.112, 0.114] |
| LLM | 0.35 | (25, 0) | 0.777 | 0.661 (0.26) | +0.116 [0.115, 0.118] |

- **The other two metrics:**
  - The mean per-batch ratio gives the same differences to within 0.002.
  - P(hire the best) is equal at floors 0.30 and 0.35 (both sit at the floor).
  - With no floor, the ordinal rule's P(hire the best) is higher: 0.257 against 0.186 on markets, and 0.274 against 0.254 on LLM.
- **The real time order changes little:** on seed 0 it gives 0.944 on markets and 0.839 on LLM.

**Caveats:**
- **(k, δ) is a tuning knob here.** The chosen classes, such as 15 candidates exactly tied at the top, contain no real batch, so the class guarantee itself does not certify these numbers. What is guaranteed is the worst-case floor on every instance. What each batch certifies from its own profile is lower: 0.88 on markets and 0.72 on LLM (`certified.csv`).
- **Only ordinal rules are covered.** A rule that uses values (or predictions) could do better on C(k, δ). That is open.
- **The n → infinity version of the LP was not solved.** The continuous LP of Chan, Chen and Jiang (2015) is the natural route.

**Novelty:**
- The LP with weighted ranks is known (BJS).
- The pieces that may be new:
  - pairing it with a worst-case floor to get a guarantee for instances with near-best candidates;
  - showing it on real batches;
  - the comparison with single cutoffs.
- **Flag for Prof. Musco or Mohammadreza:** check against the weighted-rank secretary literature (BJS 2014, Chan-Chen-Jiang 2015, and work on "rank-dependent payoffs").

## 4. Heavy-tailed i.i.d. values (proof sketch)

**Statement.** Take n i.i.d. positive values from a distribution with a regularly varying tail of index α > 0 (for example Pareto(α)). Then the cutoff rule's expected ratio tends to

L(α, τ) = sum_j P_j(τ) · Γ(1 + 1/α) Γ(j) / Γ(j + 1/α),

with P_j(τ) the limiting rank probabilities from result 1. If instead v(2)/v(1) → 1 in probability (bounded support with an upper endpoint, exponential, lognormal), the limit is 1 − τ.

**Sketch:**
- Extreme-value theory: (v(j)/v(1))_{j <= J} converges jointly to ((Γ_1/Γ_j)^{1/α})_{j <= J}, where Γ_j are the arrival times of a unit Poisson process. Also Γ_1/Γ_j ~ Beta(1, j − 1), whose 1/α moment is the gamma ratio above.
- The P_j(n, τ) converge to P_j(τ), the ratios are bounded by 1, and the rank probabilities beyond J have total mass that goes to 0 uniformly in n. Dominated convergence finishes it.
- The light-tail case follows the same way, since sum_j P_j(τ) = 1 − τ.
- **Not written out:** the uniform tail control for the ranks.

**Checks** (`pareto.csv`): Monte Carlo at n = 500 and 5,000 agrees with L(α, 1/e) within 0.003 for every α:

| α | L(α, 1/e) | best τ | L at best τ | worst case at that τ |
|---|---|---|---|---|
| 1.1 | 0.477 | 0.264 | 0.495 | 0.352 |
| 2 | 0.519 | 0.210 | 0.564 | 0.328 |
| 3 | 0.545 | 0.171 | 0.619 | 0.302 |
| 5 | 0.573 | 0.125 | 0.691 | 0.260 |
| 20 | 0.615 | 0.042 | 0.857 | 0.134 |

- **Light-tail convergence is slow:** exponential gives 0.568 at n = 100 and 0.582 at n = 500 (Task 3).

**Against real data:**
- **Markets:** the mean Hill index (14.6) gives a prediction of 0.609, against 0.624 actual. That explains 94% of the gap above 1/e.
- **LLM:** index 2.95 gives 0.544, against 0.587. That explains 80%.
- **Why the predictions fall short:** the Hill index uses only the top 10% of values, and both datasets have bounded tops (the score cap, the token cap), which push them toward the light-tail limit.
- **Novelty:** flag for a literature check.

## 5. Algorithm 1 by number of bad predictions (verifier-certified)

- m = |M| is the number of predictions with error > θ.
- The verifier minimises Karisani et al.'s case formulas over k and m2 for each m, with the m = 1 tightening from AUDIT.md, under both readings of k (`alg1_by_m.csv`).
- m = 0 means no switch, so the bound is (1 − ε)/(1 + ε) as in the paper.

| m | 1 | 2 | 3 | 5 | 10 | 20 | 400 |
|---|---|---|---|---|---|---|---|
| ROSP | 0.2245 | 0.2222 | 0.2289 | 0.2368 | 0.2411 | 0.2415 | 0.2415 |
| COSP | 0.2628 | 0.2631 | 0.2665 | 0.2660 | 0.2659 | 0.2659 | 0.2659 |

- **The simulator agrees:** on the verifier's Case 1 instances (n = 2 to 7) it gives 0.2245 to 0.2428, each 0.002 to 0.003 above the verifier value, as it should be since that instance's other values are not exactly 0.
- **The worst case is m = 1 or 2,** a single bad prediction. More bad predictions mean an earlier switch, which helps Algorithm 1 a little.
- **It explains essentially none of the real-data gap.** Real batches have many bad predictions, so this gives about 0.24 against real ratios of 0.61 to 0.66. Algorithm 1's real performance comes from the value structure (results 2 and 4), not from the prediction errors.
- **Only predictions that matter:** Fujii and Yoshida's refined error (their Section 6.1) is already a plug-in (`FujiiYoshidaRefined`). Porting it to Algorithm 1 was deprioritized by the roadmap rule: switches triggered by low-value candidates cost value on markets (−0.06) but help on LLM (+0.42) (Task 1).

## How confident we are

- **Results 1 and 2:** high. Complete proofs, checked against the exact evaluator, tightness tested.
- **Result 3:**
  - **High for each finite n.** It's an exact LP, checked against known values, the worst-case search and three independent evaluations on real data.
  - **High on the real-data gains.** Intervals are narrow, and the parameters were chosen on history batches.
  - **Medium on interpretation.** The class itself is a tuning device, and value-aware rules are not covered.
- **Result 4:** medium-high. The formula matches Monte Carlo at two sizes, but the proof is a sketch.
- **Result 5:** as reliable as the verifier, which carries the AUDIT.md caveats.

## What would change the conclusions

- **A value-aware rule beating the ordinal LP on C(k, δ).** Then result 3 is not the best possible, only the best ordinal rule.
- **A literature hit for any of the closed forms** (results 1 and 4) or for the floor-constrained weighted LP. Then the novelty claims shrink, and the real-data application remains.
- **Real batches with one standout candidate.** There every rule here falls back to its worst-case floor, and the learning-augmented algorithms (which can trust a good predictor) would win.

## Flags for Prof. Musco or Mohammadreza

1. **Is result 3 (weighted-rank LP plus worst-case floor, applied to near-best classes) known?** If not, it is the strongest candidate for a write-up.
2. **Combining predictions with result 3:** use predictions to estimate k and δ for each batch while keeping the floor. This would connect it back to learning-augmented secretary.
3. **The n → infinity limit of the floor-constrained LP** (a continuous LP), for a clean constant.
