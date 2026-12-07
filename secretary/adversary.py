"""Worst-case search over instances (gate 5).

Search results can only REFUTE a claimed bound or SUPPORT it; they never prove one.

Parameterization: n candidates, x = (log v_1..v_n, log(vhat_1/v_1)..log(vhat_n/v_n)). The ratio is
scale invariant, so this covers every instance of size n. Optionally restrict eps to a band
[eps_lo, eps_hi] (penalty outside), to trace the worst case as a function of eps.

Objective:
  n <= EXACT_MAX_N : the exact evaluator (deterministic, no sampling noise).
  n >  EXACT_MAX_N : Monte Carlo with common random numbers (the same arrival-time draws for every
                     candidate instance), then the best instance is re-evaluated on a fresh, much
                     larger sample before it is reported.

Starts: random draws plus structured starts built from the paper's case parameters
(case, m, k, m2) via verifier.instances.build, each perturbed. Optimizer: random search, then
Nelder-Mead polish from the best starts.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .core import Algorithm, Instance, run
from .evaluate import EXACT_MAX_N, exact, monte_carlo

PENALTY = 10.0


@dataclass
class SearchResult:
    ratio: float                 # objective value at the best instance (exact or CRN estimate)
    v: np.ndarray
    vhat: np.ndarray
    eps: float
    method: str
    evaluations: int
    runtime_s: float
    recheck: dict = field(default_factory=dict)   # fresh evaluation of the best instance

    def as_dict(self):
        return {"ratio": self.ratio, "eps": self.eps, "v": self.v.tolist(), "vhat": self.vhat.tolist(),
                "method": self.method, "evaluations": self.evaluations, "runtime_s": self.runtime_s,
                **{f"recheck_{k}": v for k, v in self.recheck.items()}}


def decode(x: np.ndarray, n: int):
    lv = np.clip(x[:n], -12, 12)
    le = np.clip(x[n:], -12, 12)
    v = np.exp(lv - lv.max())
    return v, v * np.exp(le)


def encode(v, vhat):
    v, vhat = np.asarray(v, float), np.asarray(vhat, float)
    return np.concatenate([np.log(v / v.max()), np.log(vhat / v)])


class Objective:
    def __init__(self, alg: Algorithm, n: int, eps_lo=0.0, eps_hi=np.inf, mc_samples=4000, seed=0):
        self.alg, self.n = alg, n
        self.eps_lo, self.eps_hi = eps_lo, eps_hi
        self.calls = 0
        self.use_exact = n <= EXACT_MAX_N
        if not self.use_exact:          # common random numbers: one fixed set of arrival times
            self.times = np.random.default_rng(seed).random((mc_samples, n))

    def ratio(self, v, vhat) -> float:
        comps = getattr(self.alg, "components", None)
        if comps is not None:
            return sum(w * self._ratio(a, v, vhat) for a, w in zip(comps, self.alg.weights) if w > 0)
        return self._ratio(self.alg, v, vhat)

    def _ratio(self, alg, v, vhat) -> float:
        inst = Instance(v, vhat)
        if self.use_exact:
            return exact(alg, inst).mean
        fixed = alg.fixed_times(inst.vhat)
        tot = 0.0
        for t in self.times:
            if fixed:
                t = t.copy()
                for i, ti in fixed.items():
                    t[i] = ti
            tot += run(alg, inst, t).expected_value
        return tot / len(self.times) / inst.v_star

    def __call__(self, x) -> float:
        self.calls += 1
        v, vhat = decode(np.asarray(x, float), self.n)
        try:
            inst = Instance(v, vhat)
        except (ValueError, AssertionError):
            return PENALTY
        pen = 0.0
        if inst.eps < self.eps_lo:
            pen = 5 * (self.eps_lo - inst.eps)
        elif inst.eps > self.eps_hi:
            pen = 5 * (inst.eps - self.eps_hi)
        try:
            return self.ratio(v, vhat) + pen
        except (ValueError, AssertionError):
            return PENALTY


def structured_starts(n, theta, rng, count):
    """Instances from the paper's case structure, padded/perturbed to n candidates."""
    from .verifier.instances import build
    out = []
    specs = []
    for case in ("C1", "C4", "C5", "C6"):
        for m in range(1, n):
            for ko in range(0, n):
                if case == "C1":
                    specs.append((case, m, 0, m - 1))
                    break
                lo = max(0, m - 1 - ko) if case in ("C4", "C5") else max(0, m - ko)
                hi = m - 1 if case in ("C4", "C5") else m
                for m2 in range(lo, hi + 1):
                    specs.append((case, m, ko, m2))
    rng.shuffle(specs)
    for case, m, ko, m2 in specs:
        try:
            inst = build(case, m, ko, m2, theta)
        except AssertionError:
            continue
        if inst.n > n:
            continue
        v, vh = list(inst.v), list(inst.vhat)
        while len(v) < n:                         # pad with accurate low-value fillers
            val = 1e-3 * (1 + len(v))
            v.append(val); vh.append(val)
        x = encode(v, vh) + rng.normal(0, 0.05, 2 * n)
        out.append(x)
        if len(out) >= count:
            break
    return out


def search(alg: Algorithm, n: int, *, eps_lo=0.0, eps_hi=np.inf, theta=None, n_random=400,
           n_structured=60, n_polish=8, maxiter=600, seed=0, mc_samples=4000,
           recheck_samples=200_000) -> SearchResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    obj = Objective(alg, n, eps_lo, eps_hi, mc_samples, seed)
    starts = [rng.normal(0, 1.5, 2 * n) * np.r_[np.ones(n), 0.6 * np.ones(n)] for _ in range(n_random)]
    if theta is not None:
        starts += structured_starts(n, theta, rng, n_structured)
    scored = sorted(((obj(x), i) for i, x in enumerate(starts)))
    best_f, best_x = math.inf, None
    for f0, i in scored[:n_polish]:
        res = minimize(obj, starts[i], method="Nelder-Mead",
                       options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-9, "adaptive": True})
        if res.fun < best_f:
            best_f, best_x = float(res.fun), res.x
    v, vhat = decode(best_x, n)
    inst = Instance(v, vhat)
    out = SearchResult(best_f, v, vhat, inst.eps, "random+structured starts, Nelder-Mead",
                       obj.calls, time.perf_counter() - t0)
    if obj.use_exact:
        out.recheck = {"method": "exact", "ratio": obj.ratio(v, vhat)}
    elif getattr(alg, "components", None) is not None:
        out.recheck = {"method": "CRN MC (mixture)", "ratio": obj.ratio(v, vhat)}
    else:
        e = monte_carlo(alg, inst, recheck_samples, seed + 10_000)
        out.recheck = {"method": f"fresh MC {recheck_samples}", "ratio": e.mean, "lo": e.lo, "hi": e.hi}
    return out
