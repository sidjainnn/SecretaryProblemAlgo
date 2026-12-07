"""Evaluators.

monte_carlo: E[ALG]/v* over random arrival times, with a 95% CI. Coin flips are exact
    expectations, so the only sampling noise comes from arrival times.
exact: E[ALG]/v* with no sampling, for small n. Works for any algorithm that compares arrival
    times only against its declared breakpoints and fixed arrival times.
stochastic: values drawn from per-candidate distributions; reports E[ALG]/E[max]
    (a stochastic benchmark, not a worst-case competitive ratio).
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from scipy import integrate

from .core import Algorithm, Instance, run, sample_times

Z95 = 1.959963984540054


@dataclass
class Estimate:
    mean: float
    lo: float
    hi: float
    se: float
    n_samples: int
    runtime_s: float
    method: str                    # "monte_carlo", "exact", "stochastic"
    p_best: Optional[float] = None  # P(hire the true best), same estimator
    switch_rate: Optional[float] = None

    def as_dict(self):
        return asdict(self)


def monte_carlo(alg: Algorithm, inst: Instance, n_samples: int, seed: int) -> Estimate:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    ratios = np.empty(n_samples)
    best = np.empty(n_samples)
    sw = np.empty(n_samples)
    istar, vstar = inst.i_star, inst.v_star
    for s in range(n_samples):
        r = run(alg, inst, sample_times(alg, inst, rng))
        ratios[s] = r.expected_value / vstar
        best[s] = r.hire_probs[istar]
        sw[s] = r.switched
    m = float(ratios.mean())
    se = float(ratios.std(ddof=1) / math.sqrt(n_samples)) if n_samples > 1 else float("nan")
    return Estimate(m, m - Z95 * se, m + Z95 * se, se, n_samples, time.perf_counter() - t0,
                    "monte_carlo", float(best.mean()), float(sw.mean()))


EXACT_MAX_N = 7


def exact(alg: Algorithm, inst: Instance) -> Estimate:
    """Exact expectation over arrival times.

    The breakpoints (and fixed arrival times) split [0, 1] into intervals. Free candidates
    (those whose time the algorithm does not fix) land in interval r with probability len_r,
    independently, and in uniformly random order within an interval. We enumerate every
    ordering of the free candidates and every split of that ordering into consecutive blocks,
    one block per interval: each (assignment, within-interval order) pair appears exactly once,
    with probability prod_r len_r^c_r / prod_r c_r!. Representative times are placed strictly
    inside each interval, so every comparison the algorithm makes has the right outcome.
    """
    if inst.n > EXACT_MAX_N:
        raise ValueError(f"exact evaluator is limited to n <= {EXACT_MAX_N}")
    t0 = time.perf_counter()
    fixed = alg.fixed_times(inst.vhat)
    cuts = sorted(set([b for b in alg.breakpoints() if 0 < b < 1] + list(fixed.values())))
    edges = [0.0] + cuts + [1.0]
    lengths = [edges[k + 1] - edges[k] for k in range(len(edges) - 1)]
    R = len(lengths)
    free = [i for i in range(inst.n) if i not in fixed]
    m = len(free)
    istar, vstar = inst.i_star, inst.v_star

    terms, best_terms, sw_terms, weights = [], [], [], []
    times = np.zeros(inst.n)
    for i, ti in fixed.items():
        times[i] = ti
    for comp in _compositions(m, R):
        w_comp = 1.0
        for L, c in zip(lengths, comp):
            w_comp *= L ** c / math.factorial(c)
        if w_comp == 0.0:
            continue
        for perm in itertools.permutations(free):
            pos = 0
            for r, c in enumerate(comp):
                a, b = edges[r], edges[r + 1]
                for j in range(c):
                    times[perm[pos]] = a + (b - a) * (j + 1) / (c + 1)
                    pos += 1
            res = run(alg, inst, times)
            terms.append(w_comp * (res.expected_value / vstar))
            best_terms.append(w_comp * res.hire_probs[istar])
            sw_terms.append(w_comp * res.switched)
            weights.append(w_comp)
    # The weights sum to 1 mathematically; dividing by their floating-point sum removes the
    # rounding in the weights themselves (so, e.g., a ratio that is 1 on every arrival order
    # evaluates to exactly 1.0).
    W = math.fsum(weights)
    mean = math.fsum(terms) / W
    return Estimate(mean, mean, mean, 0.0, len(terms), time.perf_counter() - t0, "exact",
                    math.fsum(best_terms) / W, math.fsum(sw_terms) / W)


def _compositions(m: int, R: int):
    """All (c_0, ..., c_{R-1}) with c_r >= 0 summing to m."""
    if R == 1:
        yield (m,)
        return
    for c in range(m + 1):
        for rest in _compositions(m - c, R - 1):
            yield (c,) + rest


def evaluate(alg: Algorithm, inst: Instance, n_samples: int = 4000, seed: int = 0) -> Estimate:
    """Exact when n is small enough, Monte Carlo otherwise."""
    if inst.n <= EXACT_MAX_N:
        return exact(alg, inst)
    return monte_carlo(alg, inst, n_samples, seed)


# --------------------------------------------------------------------- stochastic benchmark
def expected_max(dists) -> float:
    """E[max_i X_i] = integral_0^inf (1 - prod_i F_i(x)) dx for independent nonnegative X_i."""
    hi = max(d.ppf(1 - 1e-13) for d in dists)
    f = lambda x: 1.0 - float(np.prod([d.cdf(x) for d in dists]))
    knots = sorted(set([d.ppf(q) for d in dists for q in (0.1, 0.5, 0.9, 0.99)]))
    pts = [k for k in knots if 0 < k < hi]
    val, err = integrate.quad(f, 0.0, hi, points=pts[:50], limit=500)
    return float(val)


@dataclass
class StochasticEstimate:
    ratio_to_emax: float           # E[ALG] / E[max]
    lo: float
    hi: float
    mean_value: float
    e_max: float
    mean_ratio_to_vstar: float     # E[ALG / max] over the same draws (secondary)
    n_samples: int
    runtime_s: float
    dist_source: str
    switch_rate: Optional[float] = None
    label: str = "stochastic benchmark, E[ALG]/E[max] (not a worst-case competitive ratio)"

    def as_dict(self):
        return asdict(self)


def stochastic(alg: Algorithm, family, n_samples: int, seed: int) -> StochasticEstimate:
    """family: generators.StochasticFamily. Each sample draws fresh values from the
    distributions and fresh arrival times; predictions stay fixed."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    emax = expected_max(family.dists)
    vals = np.empty(n_samples)
    rv = np.empty(n_samples)
    sw = np.empty(n_samples)
    for s in range(n_samples):
        inst = family.draw(rng)
        r = run(alg, inst, sample_times(alg, inst, rng))
        vals[s] = r.expected_value
        rv[s] = r.expected_value / inst.v_star
        sw[s] = r.switched
    m = float(vals.mean())
    se = float(vals.std(ddof=1) / math.sqrt(n_samples))
    return StochasticEstimate(m / emax, (m - Z95 * se) / emax, (m + Z95 * se) / emax, m, emax,
                              float(rv.mean()), n_samples, time.perf_counter() - t0,
                              family.dist_source, float(sw.mean()))
