# Audit: Chen and Tang (arXiv 2612.14669) and Balkanski et al. (arXiv 2612.13514)

What was read:
- **Chen and Tang:** the full locally saved PDF (v1, 62 pages), since the HTML stops after Section 4.2. Sections 1 to 7 and Appendices A to F were read in full; the reference list was skipped.
- **Balkanski, Chatzitheodorou, Gkatzelis and Yang:** the arXiv PDF (v1, 92 pages).
  - Read in full: Sections 1 to 4 (the LP framework and instance predictions), Appendices A and C (TopTwo's analysis and the upper-bound LP).
  - Read but not implemented: Sections 5 and 6 (the max-value algorithm and PosPred, which are other prediction models).
  - Skimmed only: Appendices D and E (proofs for those two models).

**How to read this audit:**
- Each item says what is ambiguous, how it was resolved, and the evidence.
- "Resolved from the text" means the paper itself settles it.
- **Every item below was resolved. None needed a guess**, so no question to the user was needed.

## TopTwo (Balkanski et al., Algorithm 1, Section 4.2)

**TT-1. The if/else nesting of lines 5 to 26.** The PDF's text layer loses the indentation, so four readings are possible.

- **Line 8 (High-Branch test): top level, or nested under line 5 (the `≻` test)?**
  - Both readings behave the same.
  - Once a `≻` candidate has arrived, no candidate without `≻` can be best-so-far. So the High-Branch acceptance test can only fire on `≻` arrivals either way.
  - The code puts it at top level.
- **Line 11 (`else if mode = Consistency`): which `if` does it pair with?**
  - It pairs with line 8. Under either reading of line 8 it is skipped whenever mode is High-Branch, so behaviour is identical.
- **Line 22 (the Ordinal-Branch test): top level, or inside the Consistency branch of line 11?**
  - **Resolved: top level.**
  - If it were inside line 11, Ordinal-Branch would never accept a candidate arriving after the switch. But the proofs need exactly that:
    - Lemma 39 accepts r(1), arriving after î1 or î2 has switched the mode, "in Ordinal-Branch".
    - Lemma 41's event C accepts î2 after an earlier î1 caused the switch.
  - The prose also says so: "mode is updated to Ordinal-Branch and TopTwo accepts the first best-so-far candidate arriving at or after τO."
- **The arrival that causes the switch is processed by line 22 in the same step.**
  - Lemma 37 needs this: î1 with comparison `≺` is accepted at its own arrival if t ≥ 1/2.
- **Check:** with this nesting, the exact evaluator reproduces Lemma 40's bound 59/192 exactly at n = 3. The adversary also finds that value without being told (`tests/test_new_papers.py::test_toptwo_lemma_cases`).

**TT-2. î1 with comparison `=` after the mode has already left Consistency.** For example, î2 arrived first and was not best-so-far.
- Lines 12 to 14 are inside the Consistency branch, so î1 is then handled only by line 22: it needs t ≥ 1/2.
- Lemma 43's proof uses exactly this ("î1 is rejected before time 1/2").

**TT-3. `≥` versus `>` at the thresholds.** This is a measure-zero event in continuous time, so it does not matter. The code uses `≥`, as printed.

**TT-4. Cardinal implementation of the comparison q(i, 1).**
- Lemma 7 defines q from values with a fixed tie-break order, and any order is allowed.
- **Code:** the smaller index has priority. Values are distinct in `Instance`, so a tie can only be an exact equality v_i = v̂(î1) with i ≠ î1.

**TT-5. Small n.**
- Lemma 9 covers n ≥ 3. Theorem 1's proof adds two rules:
  - n = 1: accept the only candidate.
  - n = 2: accept the first arrival if its value is at least the predicted maximum, otherwise the second.
- The plug-in implements all three cases.

**TT-6. The threshold table.**
- τH(1..14) are printed to 8 decimals; τH(j) = 1/4 for j ≥ 15. They are used as printed.
- They agree with Chen and Tang's thresholds to about 1e-7 for j ≤ 9, and differ by up to 0.004 for j = 10 to 14 (`thresholds.csv`).
- **Effect on the worst case:**
  - With one candidate above every prediction, TopTwo succeeds with (1 − τH(1))²/2 = 0.30607644.
  - Its minimum over m is lower: S_5(τH) = 0.3060764332. That is 8e-9 below Chen and Tang's p_1 = 0.3060764416, and above the 0.306 that TopTwo claims.

**TT-7. Lemma 11 rests on a numerical check** (footnote 9: "see our GitHub repository").
- We redid it independently with the recursion of Lemma 46 (`chen_tang.sentinel_success`):
  - S_m(τH) > 0.306 for every m ≤ 300; the minimum, 0.3060764332, is at m = 5 (m = 1 gives 0.3060764370, m = 4 gives 0.3060764335).
  - The Lemma 45 bound at |M| = 140 evaluates to 0.3073 > 0.306.
- The recursion also matches the plug-in's exact P(best) on spike instances, m ≤ 5, to 2e-9.

## Chen and Tang

**CT-1. 1-based versus 0-based positions in the deterministic algorithm (Algorithm 4, eq. (22)).**
- **Resolved: positions are 1-based, and "position exceeds h" means j > h.**
- Evidence 1: Algorithm 4 says "for each arrival (i, v_i) at position j" and tests `j > h`, `j > s`.
- Evidence 2: the text's success probability for one large candidate, (n − s)(n − s − 1)/(2n(n − 1)), counts ordered pairs of positions both greater than s. That holds only with 1-based positions and a strict inequality.
- Evidence 3: the Section 6.2 table (n = 4..8 gives s = 1, 1, 1, 1, 2) is reproduced exactly by `det_cutoffs`.
- **Check:** with 1-based positions the exact P(best) on that one-large-candidate instance at n = 4 is exactly 1/4 (`test_deterministic_tight_quarter`). This is the tight case of Theorem 2.7, and the adversary finds it unprompted.

**CT-2. Which sentinel thresholds τ\* to use.**
- The exact optimal sequence is not printed, and two tables are given:
  - **Appendix B.1:** a feasible policy (20 thresholds, then 0.2), with min over m of p_m = p_1 > 0.30607644159.
  - **Appendix B.2:** thresholds γ_j, used only to bound the Bayesian value of one prior from above.
- **Resolved: use B.1.** Theorem 4.1's proof uses only p_m(τ) ≥ r for every m (eq. (18)), which B.1 certifies.
- **Recomputed:**
  - p_1 = 0.3060764415996, above 0.30607644159.
  - min over m ≤ 300 of p_m = p_1 (p_4 and p_5 tie with it to 1e-10). These are the counts that carry mass in the paper's least-favourable prior, as expected for an equalizing policy.

**CT-3. The constant r = S\* inside the smooth Algorithm 5** (θ = (1 − r)/(1 + r), L_j = r U_j).
- S\* is known only to an interval (Proposition B.1).
- **Resolved: r = 0.30607644159**, the certified lower end.
- The proofs of Appendix E need two things:
  - E[ALG] ≥ r·OPT in the large case, which the B.1 policy gives for this r;
  - 3/10 < r < 4/13 in the case inequalities.
- This r satisfies both.

**CT-4. Nesting of Algorithm 2, lines 15 to 18:** is the record test inside "if v_i > v̂_1"?
- Both readings behave the same: after a large arrival no smaller candidate can be a record.

**CT-5. Value ties.**
- The paper says "comparisons break value ties by increasing candidate label", where smaller labels count as larger: Section 6.2 needs candidate 1 to win ties when the predictions are correct.
- Our `Instance` requires distinct values, so records never tie. The equality tests v = v̂ are exact floating-point equalities.

**CT-6. Prediction ties** ("breaking prediction ties arbitrarily"). Our `Instance` forbids them.

**CT-7. Algorithm 2's early exception, "(i = 2 and v_2 = v̂_2)", does not test T1 < T2 explicitly.**
- The text argues it is implied: a record candidate 2 after an earlier bad arrival forces candidate 1 to be that arrival.
- **Implemented literally, and tested:** over 4000 random runs, every early acceptance of a good candidate 2 had T1 < T2.
- A large candidate 2 can still be accepted before c by the sentinel thresholds. That is not the exception.

**CT-8. Algorithm 6 as listed versus the prose** ("replace the equality test by L1 ≤ v1 ≤ U1 and use U1 for large").
- The listing has no explicit states. We checked by case analysis that it makes the same decisions as Algorithm 3 with those replacements:
  - after a value above U1, no other candidate is a record;
  - a = 1/e exceeds d = 6/25, so line 12 never accepts a large record that line 8 would reject.
- The plug-in follows the listing.

**CT-9. Deterministic smooth variant (Section 6.3).** θ = 3/5, so L1 = 5M/8 and U1 = 5M/2. Eq. (26) states L1 = U1/4 explicitly, which matches (1 − θ)/(1 + θ) = 1/4.

**CT-10. "seen1" in Algorithm 5 is set after the current arrival is processed** (lines 21 and 22).
- So candidate 1 cannot use the early exception at its own arrival, matching "Candidate 1 itself is eligible only at or after c."

**CT-11. Small n.**
- Algorithms 3, 4 and 6 accept the only arrival when n = 1.
- Algorithm 2 needs k ≥ 2, hence n ≥ 2. The plug-in also accepts the only arrival at n = 1.

**CT-12. Definition 2.4 (ε_k):**
- the second term is one-sided, (1 − v̂_k/v_i)₊ over i > k;
- a maximum over an empty set is 0.
- **Implemented as `Instance.eps_k`.** Tests check four properties:
  - eps_n = eps;
  - eps_1 equals the existing Fujii and Yoshida Section 6.1 error (`eps_refined`);
  - Proposition 2.6's monotonicity;
  - eps_k = 0 exactly when the top-k predictions are correct (Definition 2.1).

## The hard-family LP (Balkanski et al., Table 2) and the Bellman value (Chen and Tang, eq. (10))

**LP-1. The coefficient A_{t,j→t',j'}** = (1/(j + 1)) C(t − 1, j) C(t' − t − 1, j' − j − 1) / C(t' − 1, j').
- Rederived: condition on E_{t',j'}, so j' high candidates are uniform among the first t' − 1 positions.
- P(position t is high with exactly j high before it) = C(t − 1, j) C(t' − t − 1, j' − j − 1)/C(t' − 1, j').
- Being best-so-far among the first j + 1 high candidates has probability 1/(j + 1), independently of the event at t'.
- The formula is correct.

**LP-2. F_{t,j} = (t − j − 1)/(n(j + 1)).**
- Rederived as P(candidate 1 not high) × P(it is one of the t − 1 − j low slots before t) × P(that slot precedes all j earlier high arrivals)
  = ((n − k)/n) × ((t − 1 − j)/(n − k)) × (1/(j + 1)).
- The result is independent of k, as the paper says. Correct.

**LP-3. The dual certificate.**
- λ is printed to 3 decimals, sums to 1.000, and n = 500. µ is defined greedily backward in t.
- The paper only states that the dual objective is "less than 0.307" (computed by their code). We recompute it; see `lp_upper_bound.json`.
- **A bug of ours, recorded for completeness:** infeasible states (j' > t' − 1) first produced NaN coefficients, which Python's `max(0, nan)` silently turned into 0. That gave a value violating weak duality, which exposed the bug. Infeasible coefficients are now set to 0, and weak duality holds (`test_lp_tools`).

## Claims checked against the papers' own numbers

| claim | paper | our recomputation |
|---|---|---|
| p_1 = (1 − τ1)²/2 > 0.30607644159 (B.1) | Chen-Tang Prop. B.1 | 0.3060764415996 |
| min_m p_m attained at m = 1 (m ≤ 400 in the paper) | Chen-Tang B.1 | min over m ≤ 300 at m = 1 (m = 4, 5 tie to 1e-10) |
| F_48(π) < 0.30607644165 for their prior | Chen-Tang B.2 | Bellman value on a 200001-point grid (see `lp_upper_bound.json`) |
| S_m(τH) > 0.306 for all m | Balkanski Lemmas 44 to 46 | true for m ≤ 300; Lemma 45 bound at 140 = 0.3073 |
| Lemma 40 bound 59/192 | Balkanski | exact at n = 3: 0.3072917 = 59/192 |
| s table for n = 4..8 | Chen-Tang Sec. 6.2 | reproduced |
| deterministic bound 1/4 tight | Chen-Tang Thm 2.7 | exact 0.25 at n = 4 |
| dual objective < 0.307 at n = 500 | Balkanski Lemma 12 | see `lp_upper_bound.json` |
