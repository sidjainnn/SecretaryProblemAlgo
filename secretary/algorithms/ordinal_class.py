"""Optimal ordinal rule for the near-best class (Task 4; secretary.instance_bounds.class_lp).

Ignores predictions. Knows n, sees only the arrival position i and the relative rank s of each
arrival among those seen so far. The LP solution p[i, s] = P(hire the i-th arrival and it has
relative rank s) becomes the conditional rule: hire the i-th arrival of relative rank s with
probability i p[i, s] / (1 - F_{i-1}), F_{i-1} = P(hired among the first i - 1).

Guarantees (exact for this n; the LP is the Buchbinder-Jain-Singh LP):
  - every instance: E[ALG]/v* >= P(hire the best) = worst_case (>= floor);
  - instances with at least k candidates worth >= (1 - delta) v*: E[ALG]/v* >= class value.
Arrival times are only used for their order, so the rule is the same in ROSP with continuous
times (positions are uniformly random).
"""
from __future__ import annotations

import numpy as np

from ..core import Algorithm
from ..instance_bounds import class_lp


class OrdinalClassRule(Algorithm):
    def __init__(self, k: int = 5, delta: float = 0.05, floor: float = 0.0, name=None):
        self.k, self.delta, self.floor = k, delta, floor
        self.name = name or f"ordinal_class_k{k}_d{delta:g}_f{floor:g}"
        self._cache = {}

    def params(self):
        return {"k": self.k, "delta": self.delta, "floor": self.floor}

    def breakpoints(self):
        return []

    def solve(self, n):
        if n not in self._cache:
            r = class_lp(n, min(self.k, n), self.delta, self.floor)
            p = r["p"]
            F = np.r_[0.0, np.cumsum(p.sum(axis=1))]
            q = np.zeros_like(p)
            for i in range(1, n + 1):
                left = 1.0 - F[i - 1]
                if left > 1e-12:
                    q[i - 1] = np.clip(i * p[i - 1] / left, 0.0, 1.0)
            self._cache[n] = (r, q)
        return self._cache[n]

    def claimed_bound(self, inst):
        return self.solve(inst.n)[0]["worst_case"] - 1e-9

    def reset(self, vhat, dists=None):
        self.r, self.q = self.solve(len(vhat))
        self.seen = []

    def step(self, i, t, v):
        self.seen.append(v)
        pos = len(self.seen)
        s = 1 + sum(1 for x in self.seen[:-1] if x > v)
        if s > self.q.shape[1]:
            return 0.0
        return float(self.q[pos - 1, s - 1])
