"""Prophet-inequality plug-ins beyond the Samuel-Cahn median rule (prophet.py). Every rule here
needs per-candidate value distributions (Instance.dists, scipy-like: cdf, ppf, rvs) and is
scored as E[ALG]/E[max] (a stochastic benchmark, not a worst-case competitive ratio).

HalfEmax
    Single threshold T = E[max_i X_i] / 2, hire the first value >= T. Guarantee E[ALG] >=
    E[max]/2 for independent values in ANY order (Kleinberg and Weinberg 2012, single-item case;
    the E[max]/2 threshold argument is also in Samuel-Cahn's line of work).
ProphetSecretaryEHLM
    Esfandiari, Hajiaghayi, Liaghat, Monemizadeh, "Prophet Secretary", ESA 2015 / SIAM J. Discrete
    Math. 2017, arXiv 1507.01155, Theorem 1: thresholds tau_k = alpha_k * E[max] for the k-th
    ARRIVING candidate (k = 1..n, by arrival position, not time), with alpha_n = 1/(n+1) and
    alpha_k = (n alpha_{k+1} + 1)/(n+1). Hire the first k with X >= tau_k. Guarantee alpha_1(n)
    (5/9 for n = 2, -> 1 - 1/e as n grows) for independent values in uniformly random order.
ProphetSecretarySingle
    Ehsani, Hajiaghayi, Kesselheim, Singla, "Prophet Secretary for Combinatorial Auctions and
    Matroids", SODA 2018, arXiv 1710.11213 v2, Section 5.1, Theorem 19: one fixed threshold T with
    Pr[max_i X_i <= T] = 1/e; hire the first value >= T. Guarantee 1 - 1/e for independent values
    with continuous distributions in random order (arrival times i.i.d. Uniform[0, 1]).
RobustProphet
    Our variant (not from a paper): the Samuel-Cahn median threshold while every arrival's
    prediction error |1 - vhat_i/v_i| is at most theta; at the first larger error, switch for good
    to Dynkin-style secretary mode (after time tau, hire the first value beating all seen so far).
    If the instance has no distributions, a predicted prior is built from the predictions:
    candidate i ~ LogNormal(log vhat_i, sigma). cap=True lowers the threshold to at most
    max(vhat)/(1+theta), so that ihat is hired if no error exceeds theta. No guarantee is claimed;
    its worst case is measured, not assumed.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from ..core import Algorithm
from ..evaluate import expected_max
from .prophet import median_of_max


def _quantile_of_max(dists, q):
    def f(x):
        return sum(np.log(max(d.cdf(x), 1e-300)) for d in dists) - np.log(q)
    lo = min(d.ppf(1e-9) for d in dists)
    hi = max(d.ppf(1 - 1e-12) for d in dists)
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=500))


class _CachedThreshold(Algorithm):
    """Threshold computed once per distinct dists object. emax_hint: optional
    {id(dists): E[max]} supplied by the caller (for example a Monte Carlo estimate when the
    distributions are empirical step functions and numerical integration is slow)."""
    emax_hint: dict = {}

    def _emax(self, dists):
        h = self.emax_hint.get(id(dists))
        return h if h is not None else expected_max(dists)

    def _threshold(self, dists):
        raise NotImplementedError

    def reset(self, vhat, dists=None):
        if dists is None:
            raise ValueError(f"{self.name} needs per-candidate distributions (Instance.dists)")
        if getattr(self, "_cache_obj", None) is not dists:
            self._set(dists, len(vhat))
            self._cache_obj = dists
        self.k = 0

    def _set(self, dists, n):
        self.T = self._threshold(dists)

    def step(self, i, t, v):
        self.k += 1
        return 1.0 if v >= self.T else 0.0


class HalfEmax(_CachedThreshold):
    name = "prophet_half_emax"
    stochastic_guarantee = 0.5
    any_order = True

    def _threshold(self, dists):
        return self._emax(dists) / 2.0


class ProphetSecretarySingle(_CachedThreshold):
    name = "prophet_secretary_single_1e"
    stochastic_guarantee = 1 - 1 / math.e

    def _threshold(self, dists):
        return _quantile_of_max(dists, 1 / math.e)


def ehlm_alphas(n: int) -> np.ndarray:
    """alpha_1..alpha_n of Esfandiari et al. Theorem 1 (index 0 = alpha_1)."""
    a = np.empty(n)
    a[n - 1] = 1.0 / (n + 1)
    for k in range(n - 2, -1, -1):
        a[k] = (n * a[k + 1] + 1.0) / (n + 1)
    return a


class ProphetSecretaryEHLM(_CachedThreshold):
    name = "prophet_secretary_ehlm"

    @staticmethod
    def guarantee_for(n):
        return float(ehlm_alphas(n)[0])

    def _set(self, dists, n):
        self.alphas = ehlm_alphas(n)
        self.taus = self.alphas * self._emax(dists)

    def step(self, i, t, v):
        self.k += 1
        return 1.0 if v >= self.taus[self.k - 1] else 0.0


class RobustProphet(Algorithm):
    can_switch = True

    def __init__(self, theta=0.63, tau=1 / math.e, sigma=0.5, cap=False, name=None):
        self.theta, self.tau, self.sigma, self.cap = theta, tau, sigma, cap
        self.name = name or ("robust_prophet" + ("_capped" if cap else ""))

    def params(self):
        return {"theta": self.theta, "tau": self.tau, "sigma": self.sigma, "cap": self.cap}

    def breakpoints(self):
        return [self.tau]

    def reset(self, vhat, dists=None):
        self.vhat = np.asarray(vhat, float)
        key = (id(dists), tuple(self.vhat))
        if getattr(self, "_key", None) != key:
            d = dists if dists is not None else [stats.lognorm(s=self.sigma, scale=float(x)) for x in self.vhat]
            T = median_of_max(d)
            if self.cap:
                T = min(T, self.vhat.max() / (1 + self.theta))
            self.T, self._key = T, key
        self.secretary, self.t_M, self.trigger, self.seen = False, None, None, -np.inf

    def step(self, i, t, v):
        if not self.secretary and abs(1.0 - self.vhat[i] / v) > self.theta:
            self.secretary, self.t_M, self.trigger = True, t, i
        if not self.secretary:
            p = 1.0 if v >= self.T else 0.0
        else:
            p = 1.0 if (t > self.tau and v > self.seen) else 0.0
        self.seen = max(self.seen, v)
        return p

    def switch_info(self):
        return (self.secretary, self.t_M, self.trigger)
