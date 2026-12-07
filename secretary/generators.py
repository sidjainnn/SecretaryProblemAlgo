"""Instance families. Every generator takes an explicit prediction-error level `err`, so results
can be reported from strong predictor (small err) to weak predictor (large err).

Deterministic-error families set eps = max_i |1 - vhat_i/v_i| = err exactly (checked), and
keep values and predictions distinct.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats

from .core import Instance

TOL = 1e-9


def _check(inst: Instance, err: float) -> Instance:
    if abs(inst.eps - err) > TOL * max(1.0, err):
        raise AssertionError(f"{inst.name}: eps {inst.eps} != requested {err}")
    return inst


def _distinct_positive(x: np.ndarray) -> bool:
    return bool(np.all(x > 0) and len(np.unique(x)) == len(x))


def random_error(n: int, err: float, rng: np.random.Generator, values: str = "exp") -> Instance:
    """Values Exp(1) (or Unif(0,1)); each prediction is v_i times a factor drawn uniformly from
    [1-err, 1+err] (lower end clipped above 0 when err >= 1). One random candidate gets error
    exactly err, so eps = err."""
    while True:
        v = rng.exponential(1.0, n) if values == "exp" else rng.random(n)
        lo = max(1.0 - err, 0.0)
        f = rng.uniform(lo, 1.0 + err, n)
        j = rng.integers(n)
        f[j] = 1.0 + err if (err >= 1.0 or rng.random() < 0.5) else 1.0 - err
        if err >= 1.0:
            f = np.where(np.abs(1.0 - f) > err, 1.0 + err, f)
        vhat = v * f
        if _distinct_positive(v) and _distinct_positive(vhat):
            return _check(Instance(v, vhat, name=f"random_error(n={n},err={err},values={values})"), err)


def heavy_tailed(n: int, err: float, rng: np.random.Generator, alpha: float = 1.5) -> Instance:
    """Pareto(alpha) values (support [1, inf)), random multiplicative errors as random_error."""
    while True:
        v = rng.pareto(alpha, n) + 1.0
        lo = max(1.0 - err, 0.0)
        f = rng.uniform(lo, 1.0 + err, n)
        j = rng.integers(n)
        f[j] = 1.0 + err if (err >= 1.0 or rng.random() < 0.5) else 1.0 - err
        if err >= 1.0:
            f = np.where(np.abs(1.0 - f) > err, 1.0 + err, f)
        vhat = v * f
        if _distinct_positive(v) and _distinct_positive(vhat):
            return _check(Instance(v, vhat, name=f"heavy_tailed(n={n},err={err},alpha={alpha})"), err)


def hard_underpredicted_best(n: int, err: float, rng: np.random.Generator,
                             eta: float = 1e-3) -> Instance:
    """The true best i* (value 1) is under-predicted by (1-err); a second candidate j with value
    r just above (1-err)/(1+err) is over-predicted by (1+err) and becomes ihat. Everyone else
    is worth less than r/2 with errors in [-err, err]. Blind trust gets ~ (1-err)/(1+err).
    Requires 0 <= err < 1. For tiny err, j cannot outrank i*; then ihat = i*."""
    if not (0.0 <= err < 1.0):
        raise ValueError("hard_underpredicted_best needs 0 <= err < 1")
    if n < 2:
        raise ValueError("need n >= 2")
    while True:
        r = min((1.0 - err) / (1.0 + err) * (1.0 + eta), 1.0 - eta)
        v = np.empty(n)
        vhat = np.empty(n)
        v[0], vhat[0] = 1.0, 1.0 - err
        v[1], vhat[1] = r, r * (1.0 + err)
        if n > 2:
            rest = rng.uniform(0.05, 0.5, n - 2) * r
            v[2:] = rest
            vhat[2:] = rest * rng.uniform(1.0 - err, 1.0 + err, n - 2)
        perm = rng.permutation(n)
        v, vhat = v[perm], vhat[perm]
        if _distinct_positive(v) and _distinct_positive(vhat):
            return _check(Instance(v, vhat, name=f"hard_underpredicted_best(n={n},err={err})"), err)


def fy_adversarial(n: int, err: float, rng: np.random.Generator) -> Instance:
    """Fujii and Yoshida Section 7 'Adversarial': values Exp(1); the top half by value is
    predicted at (1-err)v, the bottom half at (1+err)v. Requires 0 <= err < 1."""
    if not (0.0 <= err < 1.0):
        raise ValueError("fy_adversarial needs 0 <= err < 1")
    while True:
        v = rng.exponential(1.0, n)
        rank = np.argsort(np.argsort(-v))          # 0 = largest
        f = np.where(rank < n // 2, 1.0 - err, 1.0 + err)
        vhat = v * f
        if _distinct_positive(v) and _distinct_positive(vhat):
            return _check(Instance(v, vhat, name=f"fy_adversarial(n={n},err={err})"), err)


def threshold_window(n: int, err: float, rng: np.random.Generator, theta: float,
                     kind: str = "hard") -> Instance:
    """eps just above an algorithm's switch threshold: eps = theta + err, with err a small offset
    (e.g. 1e-3 to 5e-3). kind='hard' uses hard_underpredicted_best, kind='random' uses
    random_error. Used to record the minimum ratio in that window; no claim is attached."""
    e = theta + err
    inst = (hard_underpredicted_best(n, e, rng) if kind == "hard" else random_error(n, e, rng))
    inst.name = f"threshold_window(n={n},theta={theta},offset={err},kind={kind})"
    return inst


def irrelevant_bad_prediction(n: int, err: float, rng: np.random.Generator) -> Instance:
    """Every prediction is exact except the lowest-value candidate, whose prediction is (1+err)
    times its value (error exactly err) and still below every other prediction, so it can never
    become ihat and can never beat ihat. Tests whether switching on irrelevant candidates costs
    value."""
    if n < 2:
        raise ValueError("need n >= 2")
    while True:
        v = rng.exponential(1.0, n) + 0.01
        vhat = v.copy()
        j = int(np.argmin(v))
        vhat[j] = v[j] * (1.0 + err)
        others = np.delete(vhat, j)
        if vhat[j] < others.min() and _distinct_positive(v) and _distinct_positive(vhat):
            return _check(Instance(v, vhat, name=f"irrelevant_bad_prediction(n={n},err={err})"), err)


DETERMINISTIC = {
    "random_error": random_error,
    "heavy_tailed": heavy_tailed,
    "hard_underpredicted_best": hard_underpredicted_best,
    "fy_adversarial": fy_adversarial,
    "irrelevant_bad_prediction": irrelevant_bad_prediction,
}


# --------------------------------------------------------------------- stochastic family
@dataclass
class StochasticFamily:
    """Per-candidate value distributions plus fixed point predictions taken from the same
    distributions. draw() samples true values; predictions and distributions stay fixed."""
    dists: Sequence
    vhat: np.ndarray
    dist_source: str
    name: str
    #: optional fast vectorized sampler rng -> values, equivalent in law to the dists
    sampler: Optional[Callable] = None

    @property
    def n(self):
        return len(self.vhat)

    def draw(self, rng: np.random.Generator) -> Instance:
        while True:
            if self.sampler is not None:
                v = np.asarray(self.sampler(rng), dtype=float)
            else:
                v = np.array([d.rvs(random_state=rng) for d in self.dists], dtype=float)
            if _distinct_positive(v):
                return Instance(v, self.vhat, self.dists, self.dist_source, self.name)


def stochastic_from_dists(n: int, err: float, rng: np.random.Generator, point: str = "mean",
                          loc_low: float = 0.0, loc_high: float = 2.0) -> StochasticFamily:
    """Candidate i's value ~ LogNormal(mu_i, sigma=err), mu_i ~ Unif(loc_low, loc_high).
    err is the predictor's spread: small err = strong predictor. The learning-augmented
    algorithms get one point prediction per candidate from the same distribution:
    point='mean' (exp(mu + sigma^2/2)), 'median' (exp(mu)) or 'sample' (one independent draw)."""
    if err <= 0:
        raise ValueError("stochastic_from_dists needs err > 0 (sigma of the lognormal)")
    mu = rng.uniform(loc_low, loc_high, n)
    dists = [stats.lognorm(s=err, scale=float(np.exp(m))) for m in mu]
    if point == "mean":
        vhat = np.exp(mu + err ** 2 / 2)
    elif point == "median":
        vhat = np.exp(mu)
    elif point == "sample":
        vhat = np.array([d.rvs(random_state=rng) for d in dists])
    else:
        raise ValueError("point must be mean, median or sample")
    src = (f"synthetic: candidate i ~ LogNormal(mu_i, sigma={err}), mu_i ~ Unif({loc_low},{loc_high}), "
           f"prediction = {point} of the same distribution")
    mu_fixed = mu.copy()
    sampler = lambda r: np.exp(mu_fixed + err * r.standard_normal(n))   # same law as dists
    return StochasticFamily(dists, np.asarray(vhat, float), src,
                            f"stochastic_from_dists(n={n},err={err},point={point})", sampler)
