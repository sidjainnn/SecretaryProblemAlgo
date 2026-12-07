"""Bai, Huang, Lee, Li, "Optimal Stopping with a Predicted Prior", arXiv 2511.03289 (v2, Feb 2026),
the MaxProb algorithm of Theorem 2 (Sections 3.2 and 3.3).

Model of the paper: n values i.i.d. from an unknown prior F; the algorithm gets n and ONE
predicted cdf F~ shared by all values; arrival times i.i.d. Uniform[0, 1] (random order);
objective P(hire the maximum). Per-candidate predictions are not covered by the paper.

Rule A(F~, theta) (Section 3): while nothing is hired, accept the value x arriving at time t iff
x is a record (larger than every earlier value) and F~(x) > theta(t). The threshold for MaxProb
with robustness beta in [0, 1/e] is theta_n^prob restricted to [lambda1, lambda2]:
    theta(t) = 1 on [0, lambda1]  (accept nothing), theta_n^prob(t) on (lambda1, lambda2],
    0 on (lambda2, 1]              (accept any record),
where lambda1 < lambda2 are the roots of -lambda ln lambda = beta (Eq. (2), Lambert W), and
theta_n^prob(t) is the unique q in [0, 1] with (Lemma 8)
    integral_t^1 [(1 - s + s q)^(n-1) - q^(n-1)] / (1 - s) ds = q^(n-1).
Guarantee (Theorem 2): alpha-consistent (P(best) >= alpha when F~ = F) and beta-robust (P(best)
>= beta for any F~), with alpha = beta + int_{lambda1}^{lambda2} int_s^1 e^{-gamma t/(1-s)}/t dt ds,
gamma ~ 0.804 the root of sum_k gamma^k/(k! k) = 1. beta = 0: alpha ~ 0.580 (Gilbert-Mosteller);
beta = 1/e: lambda1 = lambda2 = 1/e, which is Dynkin's rule.

Not implemented: the MaxExp algorithm (Theorem 1), whose threshold solves an integral inequality
numerically (their Appendix B) and is combined with implicit sharding; see results/notes/task2.md.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import integrate
from scipy.optimize import brentq
from scipy.special import lambertw

from ..core import Algorithm


def lambdas(beta: float):
    if beta <= 0:
        return 0.0, 1.0
    if beta >= 1 / math.e:
        return 1 / math.e, 1 / math.e
    l1 = float(np.exp(lambertw(-beta, -1).real))
    l2 = float(np.exp(lambertw(-beta, 0).real))
    return l1, l2


def _lhs_minus_rhs(q, t, n):
    m = n - 1
    f = lambda s: (np.exp(m * np.log1p(-s + s * q)) - q ** m) / (1 - s) if s < 1 else m * (q ** (m - 1)) * (1 - q)
    val, _ = integrate.quad(f, t, 1, limit=200)
    return val - q ** m


@lru_cache(maxsize=64)
def theta_prob_grid(n: int, points: int = 401):
    """theta_n^prob on a grid of t in [0, 1)."""
    ts = np.linspace(0, 1, points)[:-1]
    qs = np.array([brentq(_lhs_minus_rhs, 0.0, 1.0, args=(t, n), xtol=1e-12) for t in ts])
    return np.append(ts, 1.0), np.append(qs, qs[-1])


def gamma_const():
    return brentq(lambda g: sum(g ** k / (math.factorial(k) * k) for k in range(1, 60)) - 1, 0.1, 2)


def alpha_consistency(beta: float) -> float:
    """Theorem 2's alpha(beta)."""
    l1, l2 = lambdas(beta)
    if l2 <= l1:
        return beta
    g = gamma_const()
    inner = lambda s: integrate.quad(lambda t: math.exp(-g * t / (1 - s)) / t, s, 1)[0]
    return beta + integrate.quad(inner, max(l1, 1e-12), l2, limit=200)[0]


class PredictedPriorMaxProb(Algorithm):
    """prior: a scipy-like object with .cdf, the predicted prior F~ shared by all values. If None,
    the instance's first distribution is used (i.i.d. instances)."""

    def __init__(self, beta: float = 0.0, prior=None, name=None):
        self.beta, self.prior = beta, prior
        self.l1, self.l2 = lambdas(beta)
        self.maxprob_guarantee = (alpha_consistency(beta), beta)      # (consistency, robustness)
        self.name = name or f"predicted_prior_maxprob_beta{beta:.3g}"

    def params(self):
        return {"beta": self.beta, "lambda1": self.l1, "lambda2": self.l2,
                "prior": getattr(self.prior, "source", None) if self.prior is not None else "instance dists[0]"}

    def breakpoints(self):
        return None            # threshold varies continuously in t: no exact evaluator

    def reset(self, vhat, dists=None):
        self.F = self.prior if self.prior is not None else (dists[0] if dists is not None else None)
        if self.F is None:
            raise ValueError("needs a predicted prior (prior=...) or instance distributions")
        self.ts, self.qs = theta_prob_grid(len(vhat))
        self.seen = -np.inf

    def theta(self, t):
        if t <= self.l1:
            return 1.0
        if t > self.l2:
            return 0.0
        return float(np.interp(t, self.ts, self.qs))

    def step(self, i, t, v):
        p = 1.0 if (v > self.seen and float(self.F.cdf(v)) > self.theta(t)) else 0.0
        self.seen = max(self.seen, v)
        return p
