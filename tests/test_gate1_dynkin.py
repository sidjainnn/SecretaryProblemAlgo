"""Gate 1: Dynkin's rule. In the continuous-time model, with the true best at time t > tau,
Dynkin hires it iff nobody else arrived before t, or the best of those who did arrived before
tau (probability tau/t). Hence, exactly, for every n:
    P_n(tau) = int_tau^1 [ (1-t)^(n-1) + (1 - (1-t)^(n-1)) * tau/t ] dt,
which decreases to -tau ln tau as n grows, with maximum 1/e at tau = 1/e."""
import math

import numpy as np
import pytest
from scipy import integrate

from secretary.algorithms import Dynkin
from secretary.evaluate import exact, monte_carlo
from secretary.generators import random_error


def p_exact(n, tau):
    f = lambda t: (1 - t) ** (n - 1) + (1 - (1 - t) ** (n - 1)) * tau / t
    return integrate.quad(f, tau, 1, epsabs=1e-13, epsrel=1e-13)[0]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("tau", [0.2, 1 / math.e, 0.5])
def test_exact_evaluator_matches_formula(n, tau):
    inst = random_error(n, 0.5, np.random.default_rng(n))
    est = exact(Dynkin(tau), inst)
    assert est.p_best == pytest.approx(p_exact(n, tau), abs=1e-10)


@pytest.mark.parametrize("n,tau", [(12, 1 / math.e), (40, 0.3), (200, 1 / math.e)])
def test_monte_carlo_matches_formula(n, tau):
    inst = random_error(n, 0.5, np.random.default_rng(100 + n))
    N = 20000
    est = monte_carlo(Dynkin(tau), inst, N, seed=7)
    p = p_exact(n, tau)
    se = math.sqrt(p * (1 - p) / N)
    assert abs(est.p_best - p) <= 3.29 * se       # 99.9% two-sided


def test_limit_and_peak():
    for tau in [0.2, 1 / math.e, 0.5]:
        assert p_exact(2000, tau) == pytest.approx(-tau * math.log(tau), abs=2e-4)
        assert p_exact(5, tau) > -tau * math.log(tau)        # finite n is strictly above the limit
    grid = np.linspace(0.2, 0.55, 351)
    vals = [p_exact(2000, t) for t in grid]
    k = int(np.argmax(vals))
    assert abs(grid[k] - 1 / math.e) < 0.005
    assert vals[k] == pytest.approx(1 / math.e, abs=2e-4)
