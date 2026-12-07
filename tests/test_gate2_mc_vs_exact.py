"""Gate 2: Monte Carlo and the exact evaluator agree within CI on random instances, for every
algorithm. With K comparisons we use a Bonferroni-corrected 95% interval. NUM_TOL = 1e-12 only
absorbs floating-point rounding (e.g. an algorithm whose ratio is the same constant on every
arrival order has a "standard error" of 1e-19 from rounding); it is not a statistical margin."""
import numpy as np
import pytest
from scipy import stats

from secretary.algorithms import learning_augmented
from secretary.evaluate import exact, monte_carlo
from secretary.generators import hard_underpredicted_best, random_error

CASES = [(n, e) for n in (4, 5, 6) for e in (0.3, 0.7, 1.2)]
ALGS = learning_augmented()
NUM_TOL = 1e-12
K = len(CASES) * len(ALGS) + len(ALGS)
Z = stats.norm.ppf(1 - 0.05 / (2 * K))


def _check(alg, inst, seed):
    ex = exact(alg, inst)
    mc = monte_carlo(alg, inst, 20000, seed)
    assert abs(mc.mean - ex.mean) <= Z * mc.se + NUM_TOL, (alg.name, inst.name, mc.mean, ex.mean, mc.se)


@pytest.mark.parametrize("alg", ALGS, ids=lambda a: a.name)
@pytest.mark.parametrize("n,err", CASES)
def test_random_instances(alg, n, err):
    inst = random_error(n, err, np.random.default_rng(1000 * n + int(10 * err)))
    _check(alg, inst, seed=n)


@pytest.mark.parametrize("alg", ALGS, ids=lambda a: a.name)
def test_hard_instance(alg):
    inst = hard_underpredicted_best(6, 0.7, np.random.default_rng(5))
    _check(alg, inst, seed=11)
