"""Checks for the research tools: tiered coins, mixtures, random-beta LP."""
import numpy as np
import pytest

from secretary.algorithms import Karisani
from secretary.algorithms.mixture import Mixture
from secretary.algorithms.tiered import TieredKarisani
from secretary.core import Instance
from secretary.evaluate import exact
from secretary.adversary import Objective
from secretary.verifier.cases import COSP
from secretary.verifier.certify import certify
from secretary.verifier.random_beta import best_distribution


def test_tiered_with_equal_tiers_is_algorithm1():
    rng = np.random.default_rng(0)
    a, b = TieredKarisani(0.58, 0.37, 0.27, 0.46, 0.64), Karisani.cosp()
    for _ in range(40):
        n = int(rng.integers(2, 6))
        v = rng.random(n) + 0.01
        inst = Instance(v, v * np.exp(rng.normal(0, 0.6, n)))
        assert exact(a, inst).mean == pytest.approx(exact(b, inst).mean, abs=1e-12)


def test_mixture_objective_is_weighted_average():
    comps = [Karisani(0.58, 0.37, 0.27, 0.46, beta=b) for b in (0.5, 0.7)]
    mix = Mixture(comps, [0.3, 0.7])
    v, vh = np.array([0.2, 1.0, 0.5]), np.array([1.0, 0.9, 0.45])
    want = 0.3 * exact(comps[0], Instance(v, vh)).mean + 0.7 * exact(comps[1], Instance(v, vh)).mean
    assert Objective(mix, 3).ratio(v, vh) == pytest.approx(want, abs=1e-12)


def test_lp_on_one_point_equals_deterministic_certify():
    P = dict(COSP)
    v, w, _ = best_distribution({**P, "beta": None}, np.array([0.64]), T=12, large=(20, 40, 120))
    det = certify(P, "COSP", variant="tight_m1", T=12, large=(20, 40, 120))[0].value
    assert v == pytest.approx(det, abs=1e-12)


def test_lp_never_worse_than_best_grid_point():
    P = {**COSP, "beta": None}
    grid = np.array([0.5, 0.6, 0.64, 0.7])
    v, w, _ = best_distribution(P, grid, T=10, large=(20, 60))
    for b in grid:
        det = certify({**P, "beta": float(b)}, "COSP", variant="tight_m1", T=10, large=(20, 60))[0].value
        assert v >= det - 1e-12


def secretary_opt(n):
    """Optimal P(hire best) in the classical secretary problem with n candidates."""
    if n == 1:
        return 1.0
    return max((r - 1) / n * sum(1 / (j - 1) for j in range(r, n + 1)) if r > 1 else 1 / n
               for r in range(1, n + 1))


def test_upper_bound_lp_equals_secretary_on_n_minus_1():
    """On this hard family the LP optimum equals the classical optimum with one fewer candidate:
    consistency costs exactly one slot (ihat last), so the family cannot prove anything below 1/e."""
    from secretary.upper_bound import solve
    for n in (4, 5, 6, 7):
        z, _, _ = solve(n)
        assert z == pytest.approx(secretary_opt(n - 1), abs=1e-7)
