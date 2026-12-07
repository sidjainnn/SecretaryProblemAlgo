"""Case-analysis formulas of Karisani et al. (arXiv 2601.07482), Sections 3 and 4.

Every case bound is written as a function of the arrival time b of the top-predicted candidate
ihat (b = beta in COSP), so that
  COSP (fixed beta):     C_j(beta)
  ROSP (b ~ Unif[0,1]):  integral_0^1 c_j(b) db
  random beta (Track A): E_{b ~ D}[c_j(b)]
use one implementation. For b >= tau the integrands are the Section 3 formulas (eqs 5-23); for
b < tau they are the per-t-hat integrands of Section 4 (eqs 40-61).

Integrals are evaluated with Gauss-Legendre quadrature on the integral forms (the paper's
alternating binomial closed forms are numerically unstable for large m, k); closed forms are kept
in closed_forms.py to cross-check the transcription.

Adversary parameters: m = |M| (candidates with |1 - vhat/v| > theta), k = #{i : v_i > v_ihat},
m2 = #{i in M : v_i < v_ihat}. r = (1-eps)/(1+eps) enters only Case 6.1.

Variants (see results/verifier/AUDIT.md):
  'paper'     : formulas as printed.
  'tight_m1'  : as printed, except Case 4.2.1 with m = 1 uses b/t* in place of tau/t*.
  'corrected' : eq 55 first term uses m-1 (kept for comparison only).
"""
from __future__ import annotations

import math

import numpy as np

_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)


def integrate(f, a, b):
    """Gauss-Legendre on [a, b] (f vectorized). Returns 0 for a >= b."""
    if b <= a:
        return 0.0
    x = 0.5 * (b - a) * _GL_X + 0.5 * (b + a)
    return float(0.5 * (b - a) * np.dot(_GL_W, f(x)))


def _pow(x, e):
    return np.power(x, e) if e > 0 else np.ones_like(np.asarray(x, float))


# ------------------------------------------------------------------ building blocks
def I_sec(tau, a, b, e):
    """int_a^b (1 - (1-t)^e) tau/t dt  (switch happened before t, best-before-t before tau)."""
    a = max(a, tau)
    return integrate(lambda t: (1 - _pow(1 - t, e)) * tau / t, a, b)


def I_pow(a, b, e):
    """int_a^b (1-t)^e dt."""
    if b <= a:
        return 0.0
    return ((1 - a) ** (e + 1) - (1 - b) ** (e + 1)) / (e + 1)


# ------------------------------------------------------------------ per-b case integrands
def c1(m, b, P):
    """Case 1: ihat = i* in M."""
    tau, gam, dl = P["tau"], P["gamma"], P["delta"]
    if b < tau:
        return 0.0                                                    # eq 40, (1.1)
    q = (1 - b) ** (m - 1)
    return tau / b * dl * (1 - q) + gam * q                           # eq 5


def c2(m, b, P):
    """Case 2: ihat = i* not in M. Bounded by Case 1 with m+1 (eq 6, eq 44)."""
    return c1(m + 1, b, P)


def c4(m, k, m2, b, P, variant="paper"):
    """Case 4: ihat != i*, ihat in M, i* not in M.

    variant 'tight_m1': when m = 1 (M = {ihat}) no switch can happen before ihat arrives at b,
    so nothing is hired before b and the sufficient condition in eq 9 can use b/t* instead of
    tau/t* (the best of [0, t*) arrived before b). Not in the paper; see AUDIT.md."""
    tau, gam, dl = P["tau"], P["gamma"], P["delta"]
    if b < tau:                                                       # eqs 46-48 integrand
        return I_sec(tau, tau, 1, k) + I_pow(tau, 1, k)
    t41 = I_sec(tau, tau, b, m - 1)                                    # eq 7
    if variant == "tight_m1" and m == 1:
        t421 = integrate(lambda t: (1 - _pow(1 - t, k)) * b / t, b, 1)
    else:
        t421 = I_sec(tau, b, 1, k)                                     # eq 9
    q2 = (1 - b) ** m2
    t422 = I_pow(b, 1, k) * ((1 - q2) * (1 - dl) * tau / b + q2 * (1 - gam))   # eq 13
    return t41 + t421 + t422


def c3(m, k, m2, b, P, variant="paper"):
    """Case 3: ihat != i*, both in M. Bounded by Case 4 with m-1 (eq 45)."""
    return c4(m - 1, k, m2, b, P, variant)


def c5(m, k, m2, b, P, variant="paper"):
    """Case 5: ihat != i*, ihat not in M, i* in M."""
    tau, dl = P["tau"], P["delta"]
    if b < tau:                                                       # eq 55 integrand (per b)
        e_first = m - 1 if variant == "corrected" else m
        return (I_sec(tau, tau, 1, k) * (1 - (1 - b) ** e_first)
                + I_pow(tau, 1, k) * (1 - (1 - b) ** m2))
    t51 = integrate(lambda t: (1 - _pow(1 - t, m - 1)) * tau / t + _pow(1 - t, m - 1), tau, b)  # eq 15
    t521 = I_sec(tau, b, 1, k) * (1 - (1 - b) ** (m - 1))             # eq 16
    t522 = I_pow(b, 1, k) * (1 - (1 - b) ** m2) * (1 - dl) * tau / b  # eq 17
    return t51 + t521 + t522


def c6(m, k, m2, b, P, r=0.0):
    """Case 6: ihat != i*, neither in M. r = (1-eps)/(1+eps) for the prediction-mode hire."""
    tau, dl = P["tau"], P["delta"]
    pm = (1 - b) ** m
    if b < tau:                                                       # eqs 58-59 integrands
        return pm * r + (1 - pm) * tau * math.log(1 / tau)
    t61 = pm * r                                                      # eq 19
    t621 = I_sec(tau, tau, b, m)                                       # eq 20
    t6221 = I_sec(tau, b, 1, k) * (1 - pm)                            # eq 21
    t6222 = I_pow(b, 1, k) * (1 - (1 - b) ** m2) * (1 - dl) * tau / b  # eq 22
    return t61 + t621 + t6221 + t6222


def c6_rosp_paper(m, k, m2, P, r=0.0):
    """ROSP Case 6 exactly as eq 61: r/(m+1) + tau ln(1/tau) int_0^tau (1-(1-t)^m) dt
    + int_tau^1 (1-(1-t)^m) C6(m, t) dt  (C6 multiplied by the switch probability again)."""
    tau = P["tau"]
    a = r / (m + 1)
    bpart = tau * math.log(1 / tau) * (tau - I_pow(0, tau, m))
    cpart = integrate(lambda bs: np.array([(1 - (1 - x) ** m) * c6(m, k, m2, x, P, r=0.0) for x in bs]), tau, 1)
    # C6's own r-term inside eq 60 is a pessimistic double count; eq 58 already covers it.
    return a + bpart + cpart


# ------------------------------------------------------------------ admissible parameters
def paper_grid(T=20):
    """Algorithm 2, Regime 1: m in 0..T, k in 0..T, m2 in max(0, m-k)..m."""
    for m in range(0, T + 1):
        for k in range(0, T + 1):
            for m2 in range(max(0, m - k), m + 1):
                yield m, k, m2


def case_values(m, k, m2, b, P, r=0.0, variant="paper"):
    """Per-b values of every case whose formula is defined at (m, k, m2). Returns dict."""
    out = {}
    if m >= 1:
        out["C1"] = c1(m, b, P)
        out["C2"] = c2(m, b, P)
        out["C4"] = c4(m, k, m2, b, P, variant)
        out["C5"] = c5(m, k, m2, b, P, variant)
        out["C6"] = c6(m, k, m2, b, P, r)
    if m >= 2:
        out["C3"] = c3(m, k, m2, b, P, variant)
    return out


COSP = {"theta": 0.58, "tau": 0.37, "beta": 0.64, "gamma": 0.27, "delta": 0.46}
ROSP = {"theta": 0.63, "tau": 0.33, "gamma": 0.34, "delta": 0.66}
