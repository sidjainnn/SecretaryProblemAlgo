"""Enumerate the case formulas over admissible (m, k, m2) and report the minimum (Algorithm 2).

Conventions (see results/verifier/AUDIT.md, item A1). The paper defines k = #{i : v_i > v_ihat},
which includes i* whenever ihat != i*, yet uses (1 - t*)^k for "ihat is the best in [0, t*)",
which is the probability with k - 1 (i* itself sits at t*). Two readings are enumerated:
  kconv='lit'  : k as defined (k >= 1 in Cases 3-6, k = 0 in Cases 1-2), plugged in as printed;
  kconv='excl' : the k in the formulas counts candidates better than ihat OTHER than i*
                 (k >= 0 in every case). This is what makes (1 - t*)^k an exact probability.

Admissible m2 per case (A2). m2 = #{i in M : v_i < v_ihat}; with k_o = candidates better than ihat
other than i*:
  Case 1 (ihat = i* in M):      m2 = m - 1
  Case 4 (ihat in M, i* not):   m - 1 - k_o <= m2 <= m - 1   (ihat itself is not < itself)
  Case 5 (ihat not, i* in M):   m - 1 - k_o <= m2 <= m - 1   (i* is in M and above ihat)
  Case 6 (neither in M):        m - k_o     <= m2 <= m
Algorithm 2 as printed uses max(0, m - k) <= m2 <= m for every case.

Case 6 prediction-mode term (A3): ihat not in M has error <= theta, and i* not in M likewise,
so the hired ihat is worth at least r_theta = (1 - theta)/(1 + theta) of v*. The paper writes
(1 - eps)/(1 + eps); with eps > theta that is smaller, and the adversary can push it to 0.
Both are enumerated (r='theta' or r=0.0).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from . import cases as C

LARGE = (30, 60, 120, 400)
CASES = ("C1", "C4", "C5", "C6")
_X, _W = np.polynomial.legendre.leggauss(48)


def m2_range(case, m, ko, grid="admissible"):
    if grid == "paper":
        return max(0, m - (ko if ko >= 0 else 0)), m
    if case == "C1":
        return m - 1, m - 1
    if case in ("C4", "C5"):
        return max(0, m - 1 - ko), m - 1
    return max(0, m - ko), m


def _rosp(f, tau):
    s = 0.0
    for a, b in ((0.0, tau), (tau, 1.0)):
        x = 0.5 * (b - a) * _X + 0.5 * (b + a)
        s += 0.5 * (b - a) * sum(w * f(xx) for w, xx in zip(_W, x))
    return float(s)


def case_value(case, m, k, m2, P, model, r, variant):
    """COSP: C_j at b = beta. ROSP: integral over b in [0, 1] of the per-b integrand."""
    def per_b(b):
        if case == "C1":
            return C.c1(m, b, P)
        if case == "C4":
            return C.c4(m, k, m2, b, P, variant)
        if case == "C5":
            return C.c5(m, k, m2, b, P, variant)
        return C.c6(m, k, m2, b, P, r)
    if model == "COSP":
        return per_b(P["beta"])
    return _rosp(per_b, P["tau"])


@dataclass
class Row:
    case: str
    m: int
    k: int
    m2: int
    value: float


def enumerate_cases(P, model, *, kconv="excl", grid="admissible", r="theta", variant="paper",
                    T=20, large=LARGE, m2_all_small=True):
    """Yield Row for every evaluated (case, m, k, m2). k here is the formula's k (see kconv)."""
    rv = (1 - P["theta"]) / (1 + P["theta"]) if r == "theta" else float(r)
    ms = list(range(1, T + 1)) + list(large)
    ks = list(range(0, T + 1)) + list(large)
    for case, m, k in itertools.product(CASES, ms, ks):
        if kconv == "lit":
            if case != "C1" and k < 1:
                continue
            ko = k - 1
        else:
            ko = k
        if case == "C1" and k != 0:          # C1 does not depend on k; ihat = i* means k = 0
            continue
        lo, hi = m2_range(case, m, ko, grid)
        if lo > hi:
            continue
        m2s = range(lo, hi + 1) if (m2_all_small and hi <= T) else sorted({lo, hi})
        for m2 in m2s:
            yield Row(case, m, k, m2, case_value(case, m, k, m2, P, model, rv, variant))


def certify(P, model, **kw):
    """Return (overall min Row, {case: min Row}, all rows)."""
    rows = list(enumerate_cases(P, model, **kw))
    per = {}
    for row in rows:
        if row.case not in per or row.value < per[row.case].value:
            per[row.case] = row
    worst = min(per.values(), key=lambda r: r.value)
    return worst, per, rows
