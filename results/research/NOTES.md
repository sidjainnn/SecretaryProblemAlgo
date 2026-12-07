# Research notes (work in progress, verifier-research branch)

Labels: verifier = numerical enumeration of case formulas; adversary = exact evaluation of found instances.

1. Tightened analysis of Algorithm 1 (see results/verifier/AUDIT.md): with the m = 1 tightening the
   verifier certifies 0.2628 (COSP) and 0.2222 (ROSP) at the paper's parameters, and the adversary
   finds instances achieving exactly these values. So both numbers are Algorithm 1's actual ratios.
2. Re-optimized COSP parameters (tau 0.3748, beta 0.6397, gamma 0.2649, delta 0.4523): 0.26485 verifier.
3. Random beta (Track A): at the paper's tau, gamma, delta the best beta distribution (LP over a
   49-point grid) certifies 0.26641; the adversary reaches 0.2664 (tight). Jointly optimizing
   (tau, gamma, delta) = (0.3522, 0.2911, 0.4508) with beta in {0.52 w.p. 0.638, 0.64 w.p. 0.183,
   0.96 w.p. 0.180} certifies 0.26872 under both readings of k, and the adversary (n = 3, 4)
   reaches 0.2687 (tight). random_beta.json.
4. Tiered (value-aware) coins for ihat: NEGATIVE. The search at n = 3 found settings scoring 0.311,
   but re-attacked at n = 4, 5 with fresh seeds they fall to 0.219 to 0.234, below Algorithm 1's
   0.2649 (overfitting to n = 3). A 'hi' tier is exploited by an under-predicted i* in M.
   tiered_cosp.json.
5. ROSP re-optimized parameters (tau 0.3179, gamma 0.7169, delta 0.6386): verifier 0.23259
   (paper parameters: 0.22224, paper claim 0.221); also 0.23263 at theta = 0.6226, where
   r_theta <= c, so max{c, (1-eps)/(1+eps)} holds with no threshold window. Adversary (n = 3, 4, 5)
   reaches 0.2326 (tight). rosp_params.json.
6. COSP upper bound for consistent algorithms (open question in Karisani et al.): LP over a
   symmetric family where ihat may be over-predicted (secretary/upper_bound.py). z*(n) for
   n = 2..8: 0.5, 0.5, 0.5, 0.4583, 0.4333, 0.4278, 0.4143. NEGATIVE for this family: z*(n) equals
   the classical secretary optimum with n - 1 candidates (checked n = 4..7 in tests), i.e. the
   best algorithm puts ihat last and runs the optimal secretary rule on the rest; consistency
   costs one slot and z*(n) -> 1/e. A COSP upper bound below 1/e needs a family where waiting for
   ihat is costly, e.g. where accurate candidates other than ihat can be the best and must be
   skipped while the history looks accurate, or where ihat's own error is only revealed by later
   arrivals. That design is the next step.
