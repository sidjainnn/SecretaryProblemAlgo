"""Gate 4: with eps = 0 (every prediction exact), Algorithm 1 (both presets), Fujii-Yoshida and
its refined version hire the true best with certainty: ratio exactly 1."""
import numpy as np
import pytest

from secretary.algorithms import BlindTrust, FujiiYoshida, FujiiYoshidaRefined, Karisani
from secretary.evaluate import exact, monte_carlo
from secretary.generators import heavy_tailed, random_error

ALGS = [Karisani.rosp(), Karisani.cosp(), FujiiYoshida(), FujiiYoshidaRefined(), BlindTrust()]


@pytest.mark.parametrize("alg", ALGS, ids=lambda a: a.name)
@pytest.mark.parametrize("n", [2, 3, 5, 7])
def test_exact_eps0(alg, n):
    for gen in (random_error, heavy_tailed):
        inst = gen(n, 0.0, np.random.default_rng(n))
        assert inst.eps == 0.0
        est = exact(alg, inst)
        assert est.mean == 1.0
        assert est.switch_rate == 0.0


@pytest.mark.parametrize("alg", ALGS, ids=lambda a: a.name)
def test_large_n_eps0(alg):
    inst = random_error(100, 0.0, np.random.default_rng(3))
    est = monte_carlo(alg, inst, 500, seed=1)
    assert est.mean == 1.0 and est.se == 0.0
