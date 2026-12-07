# Audit of the Karisani et al. case analysis (gates 5 and 6)

Source: arXiv 2601.07482, Section 3 (COSP, eqs 5 to 23, Algorithm 2) and Section 4 (ROSP,
eqs 40 to 61). Code: `secretary/verifier/` (cases.py, certify.py, instances.py),
`secretary/adversary.py`. Numbers: `audit_table.csv` (from `experiments/verify_audit.py`).

Labels used below: **printed** = the paper's formulas as written; **verifier** = numerical
enumeration of case formulas (m, k <= 20 exhaustively, plus m, k in {30, 60, 120, 400}; m2 at
every admissible value when small and at both ends of its range when large, which suffices
because every formula is monotone or linear in (1 - b)^m2); **adversary** = instance found by
search and evaluated exactly (n <= 7). The verifier is numerical, not a symbolic proof.

## Transcription check

- Every case integrand matches the paper's closed forms to 1e-12 (eqs 8, 10, 13, 15 to 17, 43;
  `test_closed_forms_match_integrals`).
- Every case formula, printed and tightened, is at most the simulator's exact ratio on instances
  built to land in that case: 276 instances, COSP and ROSP, m <= 3, k <= 3, every admissible m2
  (`test_case_formulas_lower_bound_the_simulator`). No violations.

## Ambiguities found (listed, not silently resolved)

- **A1, the meaning of k.** The paper defines k = #{i : v_i > v_ihat}, which includes i* in
  Cases 3 to 6, but uses (1 - t*)^k for "ihat is the best in [0, t*)", which is exact only if
  k excludes i* (i* sits at t*). Both readings are enumerated ("lit" and "excl"). The
  conclusions below hold under both.
- **A2, the m2 range.** Algorithm 2 enumerates max(0, m - k) <= m2 <= m for every case. Some
  of these triples cannot occur: in Case 4, ihat is in M and is not below itself, so
  m2 <= m - 1; in Case 5, i* is in M and above ihat, so m2 <= m - 1. Evaluated on the
  printed grid, eq 14 at (m, k, m2) = (1, 1, 1) gives 0.163, but no instance has those
  statistics. The verifier uses the admissible range per case (certify.m2_range).
- **A3, the Case 6.1 term.** Eq 19 credits (1 - eps)/(1 + eps). With eps > theta the
  adversary can drive this to 0, and then Case 6 falls to 0.17 (COSP) or 0.12 (ROSP). But in
  Case 6 neither ihat nor i* is in M, so hiring ihat gives at least
  r_theta = (1 - theta)/(1 + theta) of v*. The verifier uses r_theta, which is valid and needed
  to reproduce either constant.
- **A4, Case 4 at m = 1 (COSP).** Eq 9 lower-bounds P(select i* | t* > beta, best of [0, t*)
  is not ihat) by tau/t*. When M = {ihat}, no switch can happen before ihat arrives at beta, so
  nothing is hired before beta and the same event has probability at least beta/t*. With the
  printed tau/t*, eq 14 at m = 1 tends to tau ln(1/beta) = 0.1651 as k grows, under every
  reading of A1 to A3. The algorithm's exact ratio on those instances is 0.2647 to 0.349
  (k = 0 to 20), so this does not contradict the theorem. It means the printed formulas,
  enumerated as in Algorithm 2, do not by themselves give 0.262. With beta/t* (variant
  `tight_m1`), the COSP minimum is 0.2628. This is a question for the authors: their
  enumeration may have handled m = 1 in a way the text does not show.

## Gate 6 results

| model | reading | verifier minimum | where |
|---|---|---|---|
| ROSP | printed, admissible m2, r_theta (either k) | **0.2211** | Case 4, m = 1, k large (limit tau(1 - tau)) |
| ROSP | same, plus m = 1 tightening | 0.2222 | Case 1, m = 2 |
| COSP | printed, admissible m2, r_theta (either k) | 0.1651 | Case 4, m = 1, k large (A4) |
| COSP | same, plus m = 1 tightening, k "excl" | **0.2628** | Case 4, m = 1, k = 0: (1 - beta)(1 - gamma) |
| COSP | same, k "lit" | 0.2631 | Case 4, m = 2 |

ROSP reproduces 0.221. COSP reproduces 0.262 only with the m = 1 tightening; the strict test
on the printed formulas is kept as an expected failure (`test_gate6_verifier.py`).

## Gate 5: the adversary finds the same numbers

Exact evaluator, n = 3 to 5, random plus structured starts, Nelder-Mead:

| algorithm | adversary minimum | matches |
|---|---|---|
| Karisani COSP | 0.2628 | verifier minimum (tightened), (1 - beta)(1 - gamma) |
| Karisani ROSP | 0.2222 | verifier minimum (tightened), Case 1 at m = 2 |
| Fujii-Yoshida | 0.2150 | their constant 0.215 |
| Dynkin (n = 4) | P(hire best) | closed form |

So, with the paper's parameters, the tightened analysis is tight: on these instances Algorithm 1
achieves exactly 0.2628 (COSP) and 0.2222 (ROSP), and the verifier certifies the same values.
Random-only starts reach 0.2222 for ROSP but stall at 0.2665 to 0.27 for COSP; structured
starts reach 0.2628 every time.

## Threshold window

The stated bound is max{c, (1 - eps)/(1 + eps)}. For eps just above theta, M is non-empty and
the case analysis certifies c, while (1 - eps)/(1 + eps) can be as large as r_theta: 0.2658
(COSP, theta = 0.58) and 0.2270 (ROSP, theta = 0.63). The case formulas do not by themselves
certify r_theta there. Exact evaluation on threshold_window instances (results/sim) found
minima 0.2700 (COSP) and 0.2278 (ROSP), above the stated bound. Not settled by this audit.
A clean way to avoid the question: choose theta with r_theta <= c, as Fujii and Yoshida do
(their 0.2151); then max{c, (1 - eps)/(1 + eps)} follows from the case analysis for every eps.

## Re-optimized parameters under the tightened analysis (COSP)

Differential evolution over (tau, beta, gamma, delta), objective = verifier minimum under both
readings of k, then re-checked on the full grid:

| parameters | verifier minimum |
|---|---|
| paper: tau 0.37, beta 0.64, gamma 0.27, delta 0.46 | 0.2628 |
| tau 0.3748, beta 0.6397, gamma 0.2649, delta 0.4523 | 0.26485 |

Three cases bind together at the optimum: Case 1 at m = 1 (gamma), Case 4 at m = 1
((1 - beta)(1 - gamma)) and Case 5 at m = 1 (beta - tau). Each is achieved by an instance
(n = 2 or 3), so at these parameters Algorithm 1's ratio is exactly 0.2649 (verifier lower bound
plus instance upper bound). The gain over 0.262 is small. Whether other parameters could do
better depends on cases whose tightness has not been tested; the three binding expressions
alone already pull in opposite directions (gamma against (1 - beta)(1 - gamma)). Larger gains
need a change to the algorithm (see results/research/).
