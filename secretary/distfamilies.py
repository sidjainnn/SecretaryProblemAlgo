"""Synthetic value-distribution families with known distributions, for validating prophet rules
(gate ST) before they touch real data. Each function returns generators.StochasticFamily with
point predictions = the distribution means.

- lognormal_family: candidate i ~ LogNormal(mu_i, sigma) (generators.stochastic_from_dists)
- iid: n copies of one scipy distribution
- pareto_family: candidate i ~ scale_i * Pareto(alpha), heavy tails
- near_two_point: the classic tight instance for single thresholds, made continuous:
  X_1 ~ Uniform(0.99, 1.01); X_2 ~ Uniform(0, 0.01) w.p. 1 - p, Uniform(0.99/p, 1.01/p) w.p. p.
  E[max] ~ 2 - p, and a fixed threshold cannot get much more than half of it.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .generators import StochasticFamily, stochastic_from_dists


class Mixture:
    """Finite mixture of scipy frozen continuous distributions (cdf, ppf, rvs, mean)."""

    def __init__(self, comps, weights):
        self.comps, self.w = comps, np.asarray(weights, float) / np.sum(weights)

    def cdf(self, x):
        return float(sum(w * c.cdf(x) for c, w in zip(self.comps, self.w)))

    def ppf(self, q):
        lo = min(c.ppf(1e-12) for c in self.comps)
        hi = max(c.ppf(1 - 1e-12) for c in self.comps)
        from scipy.optimize import brentq
        if q <= self.cdf(lo):
            return lo
        if q >= self.cdf(hi):
            return hi
        return brentq(lambda x: self.cdf(x) - q, lo, hi, xtol=1e-12)

    def rvs(self, random_state=None):
        rng = np.random.default_rng(random_state) if not isinstance(random_state, np.random.Generator) else random_state
        k = rng.choice(len(self.comps), p=self.w)
        return float(self.comps[k].rvs(random_state=rng))

    def mean(self):
        return float(sum(w * c.mean() for c, w in zip(self.comps, self.w)))


def _family(dists, name, source):
    vhat = np.array([d.mean() for d in dists]) * (1 + 1e-9 * np.arange(len(dists)))
    return StochasticFamily(list(dists), vhat, source, name)


def lognormal_family(n, sigma, seed):
    return stochastic_from_dists(n, sigma, np.random.default_rng(seed))


def iid(dist, n, label):
    return _family([dist] * n, f"iid_{label}(n={n})", f"synthetic: {n} i.i.d. copies of {label}")


def pareto_family(n, alpha, seed):
    sc = np.random.default_rng(seed).uniform(1, 3, n)
    return _family([stats.pareto(alpha, scale=s) for s in sc], f"pareto(n={n},alpha={alpha})",
                   f"synthetic: candidate i ~ s_i * Pareto({alpha}), s_i ~ Unif(1,3), seed {seed}")


def near_two_point(p=0.05):
    d1 = stats.uniform(0.99, 0.02)
    d2 = Mixture([stats.uniform(0, 0.01), stats.uniform(0.99 / p, 0.02 / p)], [1 - p, p])
    return _family([d1, d2], f"near_two_point(p={p})",
                   f"synthetic: X1 ~ U(0.99,1.01); X2 ~ U(0,0.01) w.p. {1 - p}, U({0.99 / p:g},{1.01 / p:g}) w.p. {p}")


def validation_families():
    return [lambda: lognormal_family(2, 0.5, 1), lambda: lognormal_family(10, 1.0, 2),
            lambda: lognormal_family(50, 0.3, 3), lambda: pareto_family(10, 1.5, 4),
            lambda: pareto_family(20, 3.0, 5), lambda: iid(stats.uniform(0, 1), 10, "Uniform(0,1)"),
            lambda: iid(stats.expon(), 20, "Exp(1)"), lambda: near_two_point(0.05)]
