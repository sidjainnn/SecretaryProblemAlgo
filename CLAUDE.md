# Secretary Problem with Predictions: Research Toolkit

Context file for Claude Code. Read this fully before writing any code.

## Who and what

- Team: Sidharth Jain, Amal Krishna, Rahul Saini, Rayyan (UMass Amherst, ERSP).
- Mentors: Prof. Cameron Musco and Mohammadreza Daneshvaramoli (UMass Theory Group).
- Goal: build tools that test, attack and (where possible) certify competitive-ratio
  guarantees for the secretary problem with predictions, then use them to find an
  improved algorithm or bound.
- Audience for results: a theory professor. Correctness and honest reporting matter more
  than speed or polish. Never overclaim.

## The problem (get these definitions exactly right)

- n candidates. Candidate i has a true value v_i > 0 and a prediction v̂_i > 0.
  All predictions are known in advance. v_i is revealed only when i arrives.
- Arrival model (continuous time): each candidate arrives at time t_i in [0, 1].
  - ROSP (random order): t_i drawn i.i.d. Uniform(0, 1).
  - COSP (chosen order): the algorithm sets the arrival times.
- On arrival the algorithm must hire or reject immediately and irrevocably. It hires at most one.
- Objective: value maximization (NOT probability of hiring the best).
- Competitive ratio = min over all instances of E[value hired] / v*, where v* = max_i v_i.
  The expectation is over arrival times and the algorithm's own randomness.
- Prediction error: eps = max_i |1 - v̂_i / v_i| (the WORST single prediction).
  Equivalently (1 - eps) v_i <= v̂_i <= (1 + eps) v_i for all i.
- î = argmax_i v̂_i (top-predicted candidate). i* = argmax_i v_i (true best).

## Known results (the targets the tools must reproduce)

| Result | Value | Source |
|---|---|---|
| Dynkin's rule, no predictions | 1/e ≈ 0.368, best possible | Dynkin 1963 |
| Fujii and Yoshida, ROSP | max{0.215, (1-eps)/(1+eps)} | Fujii and Yoshida, Math. of OR 2024, arXiv 2306.08340 |
| Karisani et al. Algorithm 1, ROSP | max{0.221, (1-eps)/(1+eps)} | Karisani, Daneshvaramoli, Beyhaghi, Hajiesmaili, Musco, ITCS 2026, arXiv 2601.07482 |
| Karisani et al. Algorithm 1, COSP | max{0.262, (1-eps)/(1+eps)} | same |
| Upper bound for any consistent algorithm, ROSP | 1/3 | Choo and Ling 2024 |

Read arXiv 2601.07482 directly for exact formulas. Section 3 is COSP, Section 4 is ROSP,
Section 5 shows randomized and deterministic algorithms are equivalent in the random-arrival model.

## Algorithms to implement as plug-ins

1. **Dynkin**: reject everyone before time tau = 1/e, then hire the first candidate better
   than everyone seen so far.
2. **Blind trust**: hire î when it arrives.
3. **Fujii and Yoshida (Learned Dynkin)**: prediction mode waits for î; if any arriving
   candidate has |1 - v̂_i/v_i| > theta, switch permanently to Dynkin-style secretary mode.
   Check the paper for exact parameters and secretary-mode rules before implementing.
4. **Karisani et al. Algorithm 1** (exact pseudocode, from the paper):
   ```
   î = argmax v̂_i
   COSP: t_î = beta, all others t_i ~ Unif(0,1).   ROSP: all t_i ~ Unif(0,1)
   mode = Prediction
   for i in increasing order of t_i:
       if |1 - v̂_i/v_i| > theta and mode == Prediction:
           mode = Secretary; t_M = t_i          # first large deviation triggers the switch
       if mode == Prediction and i == î:
           hire i
       elif mode == Secretary and t_i > tau and v_i > max{v_j : t_j < t_i}:
           if i == î and t_i == t_M: hire i with probability gamma
           elif i == î:               hire i with probability delta
           else:                      hire i
   ```
   - COSP parameters: theta=0.58, tau=0.37, beta=0.64, gamma=0.27, delta=0.46 (claims 0.262)
   - ROSP parameters: theta=0.63, tau=0.33, gamma=0.34, delta=0.66 (claims 0.221)
   - Compute the coin flips (gamma, delta) as exact expected values, not by sampling.

## Repo layout (target)

```
secretary/
  core.py          # Instance, Algorithm interface, arrival-time generation
  algorithms/      # one file per algorithm, all share the interface
  generators.py    # instance families with exact control of eps
  evaluate.py      # Monte Carlo (with CIs) and exact/high-precision small-n evaluator
  adversary.py     # worst-case search
  verifier/        # case-analysis formulas from Karisani et al. (Sections 3 and 4)
  viz/             # single-instance timeline + summary plots (keep minimal)
tests/             # every validation gate below is a test
experiments/       # scripts that produce results; each writes to results/ with a seed
results/
```

Python, numpy, scipy, matplotlib. Use pytest. Fixed seeds everywhere. Every experiment
records: algorithm, parameters, n, eps, generator, seed, estimate, 95% CI, runtime.

## Algorithm interface

An algorithm receives all predictions up front (and, in COSP, may set arrival times), then
sees candidates one at a time in arrival order with (index, arrival time, true value), and
returns a hire probability in [0, 1] for that candidate. Returning probabilities lets the
evaluator compute expectations exactly instead of sampling coin flips.

## Validation gates (nothing downstream is trusted until these pass)

1. Dynkin's win probability matches -alpha ln(alpha), peak 1/e at alpha = 1/e, within CI.
2. Monte Carlo and the small-n evaluator agree within CI on random instances.
3. No algorithm ever scores below its proven bound on generated instances (beyond noise).
   A violation means a bug first. Only after ruling out bugs is it a finding.
4. With eps = 0, Algorithm 1 and Fujii-Yoshida achieve ratio 1 (consistency check).
5. The adversarial search, without being told, finds instances near the known worst cases.
6. The verifier reproduces 0.221 (ROSP) and 0.262 (COSP) from the paper's formulas.

## Worst-case search (adversary.py)

- Monte Carlo gives AVERAGE behaviour. Worst case needs adversarial search or the verifier.
- Search over structured instances, not raw vectors: the paper's worst cases are described by
  m = |M| (candidates whose prediction error exceeds theta), k = number of candidates truly
  better than î, and m2 = number of candidates in M worth less than î. Parameterize by
  these plus value/prediction gaps.
- Use common random numbers (same arrival-time samples) when comparing candidates in the
  search, then re-evaluate the best instance found with a fresh, much larger sample, to avoid
  reporting a noise minimum.
- Methods: random search baseline, then simulated annealing or CMA-ES.
- Search results can only REFUTE a claimed bound or SUPPORT it. They never prove it.

## Case-analysis verifier (verifier/)

- Transcribe the case formulas C_0 ... C_6 from Sections 3 (COSP) and 4 (ROSP) of
  arXiv 2601.07482, enumerate m, k, m2 <= 20, and apply the paper's large-parameter bounds.
- The paper's HTML and PDF have rendering errors (lost hats on v̂, broken case references).
  When a formula is ambiguous, STOP and list the ambiguity. Never guess silently.
- Cross-check every case formula against the simulator on an instance built to land in that case.
- COSP in the paper mostly presents beta > tau. A random beta needs the beta < tau formulas too.
- Random beta: the adversary picks the instance after the beta distribution is fixed, so the
  bound is min over instances of E_beta[C(instance, beta)], NOT E_beta[min over instances].

## Research tracks (after the gates pass)

- **Track A, random beta in COSP**: the paper leaves "a distribution over the arrival time of
  î" as future work. Search over beta distributions with the verifier; report whether any beats 0.262.
- **Track B, smarter switching**: the max-error eps means one bad prediction among hundreds
  kills consistency. On real data Algorithm 1 switched in 93 to 100% of batches. Candidate
  ideas: switch only on errors that could matter (î, or candidates able to beat î), gradual
  trust decay, per-candidate tolerance from conformal intervals. Every variant must keep a
  provable robustness floor. A naive "only candidates that could beat î" rule already failed
  on real data, so start by attacking variants with the adversary.
- **Track C, real data**: existing script `secretary_batches.py` runs the algorithms on Azure
  LLM traces and Manifold markets in time batches. The prophet baseline there used one pooled
  empirical threshold, which the mentor rejected. Fix: give each candidate its own distribution
  from the predictor's residuals (or quantile intervals), so prophet and the learning-augmented
  algorithms use the same prediction model.

## Reporting rules

- Separate clearly: proven bound / verifier-certified / adversary-found / Monte Carlo average.
- Always report CIs for Monte Carlo numbers and the number of samples.
- Report negative results; they are useful.
- Never tune parameters on the same instances used to report results.
- In any write-up for the team, do not use em dashes.
