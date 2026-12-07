"""Gate 6: the verifier reproduces 0.221 (ROSP) and 0.262 (COSP) from the paper's case formulas.

Findings recorded in results/verifier/AUDIT.md:
  - ROSP: the printed formulas give 0.2211 once m2 is restricted to its admissible range per case
    (A2) and Case 6.1 uses r_theta = (1-theta)/(1+theta) (A3). Passes.
  - COSP: the printed eq 14 gives tau ln(1/beta) = 0.1651 at m = 1, k large, under every reading.
    The simulator gives >= 0.2628 on those instances, so this is looseness in the printed bound,
    not a violation. With the m = 1 tightening (b/t* in eq 9) the minimum is 0.2628 >= 0.262.
    The strict paper-formula test is kept and marked xfail(strict=True): it documents that the
    printed formulas alone do not reproduce 0.262, and will flag if that ever changes.
"""
import math

import pytest

from secretary.algorithms import Karisani
from secretary.evaluate import exact, monte_carlo
from secretary.verifier import cases as C
from secretary.verifier.certify import case_value, certify, m2_range
from secretary.verifier.instances import build


def test_closed_forms_match_integrals():
    """Spot-check the quadrature against the paper's closed forms (eqs 8, 10, 13, 15, 43)."""
    P = C.COSP
    tau, be, gam, dl = P["tau"], P["beta"], P["gamma"], P["delta"]
    for m, k, m2 in [(1, 0, 0), (2, 3, 1), (5, 4, 2), (8, 1, 7)]:
        eq8 = tau * sum(math.comb(m - 1, i) * (-1) ** (i + 1) * (be ** i - tau ** i) / i for i in range(1, m))
        eq10 = tau * sum(math.comb(k, i) * (-1) ** (i + 1) * (1 - be ** i) / i for i in range(1, k + 1))
        q = (1 - be) ** m2
        eq13 = (1 - be) ** (k + 1) / (k + 1) * ((1 - q) * (1 - dl) * tau / be + q * (1 - gam))
        assert C.c4(m, k, m2, be, P) == pytest.approx(eq8 + eq10 + eq13, abs=1e-12)
        eq15 = eq8 + ((1 - tau) ** m - (1 - be) ** m) / m
        eq16 = eq10 * (1 - (1 - be) ** (m - 1))
        eq17 = (1 - be) ** (k + 1) / (k + 1) * (1 - q) * (1 - dl) * tau / be
        assert C.c5(m, k, m2, be, P) == pytest.approx(eq15 + eq16 + eq17, abs=1e-12)
    R = C.ROSP
    for m in (1, 2, 4, 9):
        eq43 = (R["delta"] * R["tau"] * sum(math.comb(m - 1, i) * (-1) ** (i + 1) * (1 - R["tau"] ** i) / i
                                            for i in range(1, m))
                + R["gamma"] * (1 - R["tau"]) ** m / m)
        assert case_value("C1", m, 0, m - 1, R, "ROSP", 0.0, "paper") == pytest.approx(eq43, abs=1e-9)


def test_gate6_rosp_reproduces_0221():
    worst, per, _ = certify(C.ROSP, "ROSP", kconv="excl", grid="admissible", r="theta", variant="paper")
    assert worst.value >= 0.221
    assert worst.value == pytest.approx(0.2211, abs=5e-4)
    assert (worst.case, worst.m) == ("C4", 1)


@pytest.mark.xfail(strict=True, reason="printed eq 14 gives 0.1651 at m=1, large k (AUDIT.md A4)")
def test_gate6_cosp_reproduces_0262_from_printed_formulas():
    worst, _, _ = certify(C.COSP, "COSP", kconv="excl", grid="admissible", r="theta", variant="paper")
    assert worst.value >= 0.262


def test_gate6_cosp_reproduces_0262_with_m1_tightening():
    for kconv in ("excl", "lit"):
        worst, _, _ = certify(C.COSP, "COSP", kconv=kconv, grid="admissible", r="theta", variant="tight_m1")
        assert worst.value >= 0.262
    worst, _, _ = certify(C.COSP, "COSP", kconv="excl", grid="admissible", r="theta", variant="tight_m1")
    assert worst.value == pytest.approx(0.2628, abs=5e-4)


@pytest.mark.parametrize("model", ["COSP", "ROSP"])
def test_case_formulas_lower_bound_the_simulator(model):
    """Every case formula (printed and tightened) is <= the algorithm's ratio on an instance built
    to land in that case (exact evaluator for n <= 7, otherwise 40k-sample MC minus 4 s.e.)."""
    P = C.COSP if model == "COSP" else C.ROSP
    alg = Karisani.cosp() if model == "COSP" else Karisani.rosp()
    r = (1 - P["theta"]) / (1 + P["theta"])
    for case in ("C1", "C4", "C5", "C6"):
        for m in (1, 2, 3):
            for ko in ((0,) if case == "C1" else (0, 1, 2, 3)):
                lo, hi = m2_range(case, m, ko)
                for m2 in range(lo, hi + 1):
                    inst = build(case, m, ko, m2, P["theta"])
                    if inst.n <= 7:
                        sim, slack = exact(alg, inst).mean, 1e-9
                    else:
                        e = monte_carlo(alg, inst, 40000, 3)
                        sim, slack = e.mean, 4 * (e.hi - e.mean) / 1.96
                    for var in ("paper", "tight_m1"):
                        f = case_value(case, m, ko, m2, P, model, r, var)
                        assert sim >= f - slack, (case, m, ko, m2, var, sim, f)
