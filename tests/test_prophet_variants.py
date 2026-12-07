"""Task 2 plug-ins: constants from the papers, thresholds, and guarantees on synthetic data."""
import math

import numpy as np
import pytest
from scipy import stats

from secretary.algorithms import (HalfEmax, PredictedPriorMaxProb, Prophet, ProphetSecretaryEHLM,
                                  ProphetSecretarySingle, RobustProphet)
from secretary.algorithms.predicted_prior import alpha_consistency, gamma_const, lambdas
from secretary.algorithms.prophet_variants import ehlm_alphas
from secretary.check import pb, st
from secretary.distfamilies import iid, lognormal_family, near_two_point
from secretary.evaluate import expected_max, stochastic


def test_ehlm_alphas_match_paper():
    assert ehlm_alphas(2) == pytest.approx([5 / 9, 1 / 3])
    a = ehlm_alphas(3)
    assert a[1:] == pytest.approx([7 / 16, 1 / 4])
    assert a[0] == pytest.approx(sum(3 ** i / 4 ** (i + 1) for i in range(3)))
    assert ehlm_alphas(5000)[0] == pytest.approx(1 - 1 / math.e, abs=1e-4)
    assert np.all(np.diff(ehlm_alphas(50)) < 0)


def test_predicted_prior_constants():
    assert gamma_const() == pytest.approx(0.8043, abs=1e-4)
    assert alpha_consistency(0.0) == pytest.approx(0.5802, abs=1e-3)
    l1, l2 = lambdas(1 / 3)
    assert (l1, l2) == pytest.approx((0.2204, 0.5385), abs=1e-3)
    assert -l1 * math.log(l1) == pytest.approx(1 / 3) and -l2 * math.log(l2) == pytest.approx(1 / 3)
    assert lambdas(1 / math.e) == pytest.approx((1 / math.e, 1 / math.e))


def test_thresholds():
    fam = lognormal_family(6, 0.5, 1)
    a = ProphetSecretarySingle(); a.reset(fam.vhat, fam.dists)
    assert np.prod([d.cdf(a.T) for d in fam.dists]) == pytest.approx(1 / math.e, abs=1e-9)
    b = HalfEmax(); b.reset(fam.vhat, fam.dists)
    assert b.T == pytest.approx(expected_max(fam.dists) / 2)
    c = Prophet(); c.reset(fam.vhat, fam.dists)
    assert np.prod([d.cdf(c.T) for d in fam.dists]) == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("alg", [Prophet(), HalfEmax(), ProphetSecretarySingle(), ProphetSecretaryEHLM()],
                         ids=lambda a: a.name)
def test_stochastic_guarantees(alg):
    status, msg = st(alg, samples=1500)
    assert status == "PASS", msg


def test_any_order_rules_are_tight_on_two_point_example():
    """Median and E[max]/2 thresholds get about 1/2 when the safe value arrives first."""
    from secretary.check import _FixedOrder
    fam = near_two_point(0.01)
    for a in (Prophet(), HalfEmax()):
        r = stochastic(_FixedOrder(a), fam, 20000, 1)
        assert 0.45 < r.ratio_to_emax < 0.56


def test_predicted_prior_guarantees():
    status, msg = pb(PredictedPriorMaxProb(1 / 3), samples=4000)
    assert status == "PASS", msg


def test_robust_prophet_switches_and_caps():
    a = RobustProphet(theta=0.5, cap=True)
    v = np.array([1.0, 2.0, 10.0]); vh = np.array([1.0, 2.0, 3.0])        # candidate 2 is 70% off
    a.reset(vh)
    assert a.T <= 3.0 / 1.5 + 1e-12
    assert a.step(2, 0.1, 10.0) == 0.0 and a.secretary        # switch, before tau: no hire
    assert a.step(0, 0.5, 1.0) == 0.0                          # not a record
