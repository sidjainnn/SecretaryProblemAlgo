# Research notes (work in progress, verifier-research branch)

Labels: verifier = numerical enumeration of case formulas; adversary = exact evaluation of found instances.

1. Tightened analysis of Algorithm 1 (see results/verifier/AUDIT.md): with the m = 1 tightening the
   verifier certifies 0.2628 (COSP) and 0.2222 (ROSP) at the paper's parameters, and the adversary
   finds instances achieving exactly these values. So both numbers are Algorithm 1's actual ratios.
2. Re-optimized COSP parameters (tau 0.3748, beta 0.6397, gamma 0.2649, delta 0.4523): 0.26485 verifier.
3. Random beta (Track A): at the paper's tau, gamma, delta the best beta distribution (LP over a
   49-point grid) certifies 0.26641; the adversary reaches 0.2664 (tight). The joint search over
   (tau, gamma, delta) had reached about 0.2684 when the session stopped; final output goes to
   random_beta.json (experiments/research_random_beta.py).
4. Tiered (value-aware) coins for ihat: after about 300 search evaluations no setting beat 0.2649
   at n = 3 (adversary). A 'hi' tier is exploited by an under-predicted i* in M. Likely negative.
5. ROSP re-optimization under the tightened analysis: running (rosp_params.json).
6. COSP upper bound for consistent algorithms (open question in Karisani et al.): LP over a
   symmetric family where ihat may be over-predicted (secretary/upper_bound.py). z*(n) for
   n = 2..6: 0.5, 0.5, 0.5, 0.4583, 0.4333. These are upper bounds for this family only and are
   still above 1/e; whether z*(n) drops below 1/e for larger n is not known yet. Next: larger n
   (aggregate states), adaptive order, richer families.
