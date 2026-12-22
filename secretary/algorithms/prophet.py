"""Single-threshold prophet rule (Samuel-Cahn 1984): threshold T = median of the distribution of
max_i X_i, i.e. prod_i F_i(T) = 1/2; hire the first candidate with value >= T.
Guarantee for independent continuous values in any order: E[ALG] >= E[max]/2.
Needs one value distribution per candidate (Instance.dists)."""
import numpy as np
from scipy.optimize import brentq

from ..core import Algorithm


def median_of_max(dists) -> float:
    def f(x):
        with np.errstate(divide="ignore"):
            return sum(np.log(max(d.cdf(x), 1e-300)) for d in dists) - np.log(0.5)
    lo = min(d.ppf(1e-9) for d in dists)
    hi = max(d.ppf(1 - 1e-12) for d in dists)
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=500))


class Prophet(Algorithm):
    name = "prophet_median_max"
    stochastic_guarantee = 0.5
    any_order = True               # guarantee holds for any arrival order

    def reset(self, vhat, dists=None):
        if dists is None:
            raise ValueError("prophet needs per-candidate distributions (Instance.dists)")
        if getattr(self, "_cache_obj", None) is not dists:   # same family: reuse threshold
            self.T = median_of_max(dists)
            self._cache_obj = dists

    def step(self, i, t, v):
        return 1.0 if v >= self.T else 0.0
