"""Track A: a random arrival time for ihat in COSP.

The adversary fixes the instance after the distribution D of beta is chosen, so the certified
value is  min over (case, m, k, m2) of E_{b ~ D}[C_case(m, k, m2, b)]  (not E_b of the minimum).
For a distribution on a finite grid of b this is a linear program in the weights:
  maximize t  subject to  sum_b w_b C_j(m, k, m2, b) >= t  for every admissible row,
                          sum_b w_b = 1, w >= 0.
Per-b formulas: Section 3 for b >= tau (with the m = 1 tightening, AUDIT.md A4) and the
per-t-hat integrands of Section 4 for b < tau.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog

from . import cases as C
from .certify import CASES, LARGE, m2_range


def rows(P, kconv="excl", T=20, large=LARGE):
    ms = list(range(1, T + 1)) + list(large)
    ks = list(range(0, T + 1)) + list(large)
    for case, m, k in itertools.product(CASES, ms, ks):
        if case == "C1" and k != 0:
            continue
        if kconv == "lit" and case != "C1" and k < 1:
            continue
        ko = k - 1 if (kconv == "lit" and case != "C1") else k
        lo, hi = m2_range(case, m, ko)
        if lo > hi:
            continue
        for m2 in (range(lo, hi + 1) if hi <= T else sorted({lo, hi})):
            yield case, m, k, m2


def matrix(P, bgrid, variant="tight_m1", kconv="excl", T=20, large=LARGE):
    r = (1 - P["theta"]) / (1 + P["theta"])
    keys, A = [], []
    for case, m, k, m2 in rows(P, kconv, T, large):
        vals = []
        for b in bgrid:
            if case == "C1":
                vals.append(C.c1(m, b, P))
            elif case == "C4":
                vals.append(C.c4(m, k, m2, b, P, variant))
            elif case == "C5":
                vals.append(C.c5(m, k, m2, b, P, variant))
            else:
                vals.append(C.c6(m, k, m2, b, P, r))
        keys.append((case, m, k, m2))
        A.append(vals)
    return keys, np.array(A)


def best_distribution(P, bgrid, **kw):
    """Return (value, weights, binding rows) of the LP."""
    keys, A = matrix(P, bgrid, **kw)
    nb = len(bgrid)
    c = np.zeros(nb + 1)
    c[-1] = -1.0                                            # maximize t
    A_ub = np.hstack([-A, np.ones((A.shape[0], 1))])        # t - A w <= 0
    b_ub = np.zeros(A.shape[0])
    A_eq = np.hstack([np.ones((1, nb)), np.zeros((1, 1))])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * nb + [(None, None)], method="highs")
    w = res.x[:nb]
    val = float((A @ w).min())
    slack = A @ w - val
    binding = [keys[i] for i in np.where(slack < 1e-7)[0]]
    return val, w, binding
