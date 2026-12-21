"""Task 4: instance-dependent guarantees. Closed forms against the exact evaluator, tightness of
the class bound, the ordinal LP, and the heavy-tail limit."""
import math

import numpy as np
import pytest

from secretary.algorithms import Dynkin, OrdinalClassRule
from secretary.core import Instance
from secretary.evaluate import cutoff_rank_probs, exact
from secretary.instance_bounds import (class_bound, class_lp, frechet_ratio_moment, pareto_limit,
                                       rank_probs_inf, topk_prob, topk_prob_inf)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 40, 300])
@pytest.mark.parametrize("tau", [0.05, 1 / math.e, 0.33, 0.7])
def test_topk_closed_form_matches_rank_integral(n, tau):
    S = np.cumsum(cutoff_rank_probs(n, tau))
    for k in range(1, n + 1):
        assert topk_prob(n, tau, k) == pytest.approx(S[k - 1], abs=1e-10)


def test_limit():
    for tau in (0.1, 1 / math.e, 0.5):
        assert topk_prob_inf(tau, 1) == pytest.approx(tau * math.log(1 / tau))
        for k in (1, 2, 5):
            assert topk_prob(4000, tau, k) == pytest.approx(topk_prob_inf(tau, k), abs=1e-6)
        P = rank_probs_inf(tau, 3000)
        assert P.sum() == pytest.approx(1 - tau, abs=1e-6)


@pytest.mark.parametrize("n,k,delta", [(4, 2, 0.1), (5, 3, 0.2), (6, 2, 0.05), (7, 4, 0.3)])
def test_class_bound_valid_and_tight_exact(n, k, delta):
    rng = np.random.default_rng(n * 10 + k)
    for tau in (0.2, 1 / math.e, 0.5):
        b = class_bound(tau, k, delta, n)
        for _ in range(25):                                    # random instances in C(k, delta)
            top = 1 - delta * rng.random(k - 1) * 0.999
            rest = (1 - delta) * rng.random(n - k) * 0.999
            v = np.r_[1.0, top, rest] * (1 + 1e-9 * np.arange(n))
            assert exact(Dynkin(tau), Instance(v, v)).mean >= b - 1e-9
        eps = 1e-6                                             # extremal instance
        v = np.r_[1.0, (1 - delta) * (1 + eps * np.arange(1, k)), eps * np.arange(1, n - k + 1)]
        assert exact(Dynkin(tau), Instance(v, v)).mean == pytest.approx(b, abs=1e-4)


def test_lp_known_values():
    assert class_lp(100, 1, 0.0)["value"] == pytest.approx(0.3710, abs=1e-4)       # classical n = 100
    assert class_lp(2, 1, 0.0)["value"] == pytest.approx(0.5)
    assert class_lp(3, 1, 0.0)["value"] == pytest.approx(0.5)
    top2 = class_lp(200, 2, 0.0)["value"]                       # Gilbert-Mosteller / Gusein-Zade: -> 0.5736
    assert 0.5736 < top2 < 0.58


@pytest.mark.parametrize("n,k,delta,floor", [(5, 2, 0.1, 0.0), (6, 3, 0.05, 0.3), (7, 3, 0.2, 0.25)])
def test_ordinal_rule_guarantees_exact(n, k, delta, floor):
    alg = OrdinalClassRule(k, delta, floor)
    r = class_lp(n, k, delta, floor)
    assert r["worst_case"] >= floor - 1e-9
    rng = np.random.default_rng(n + k)
    for _ in range(20):                                         # any instance: >= P(hire best)
        v = rng.lognormal(0, 2, n)
        assert exact(alg, Instance(v, v)).mean >= r["worst_case"] - 1e-9
    for _ in range(20):                                         # class instances: >= class value
        v = np.r_[1.0, 1 - delta * rng.random(k - 1) * 0.999, (1 - delta) * rng.random(n - k) * 0.999]
        assert exact(alg, Instance(v, v)).mean >= r["value"] - 1e-9
    eps = 1e-6
    v = np.r_[1.0, (1 - delta) * (1 + eps * np.arange(1, k)), eps * np.arange(1, n - k + 1)]
    assert exact(alg, Instance(v, v)).mean == pytest.approx(r["value"], abs=1e-4)


def test_pareto_limit():
    assert frechet_ratio_moment(1, 2.0) == pytest.approx(1.0)
    assert frechet_ratio_moment(3, 1.0) == pytest.approx(1 / 3)       # E[Beta(1, 2)] = 1/3
    rng = np.random.default_rng(0)
    n, P = 2000, cutoff_rank_probs(2000, 1 / math.e)
    r = [P @ (s := np.sort(rng.pareto(2.0, n) + 1)[::-1]) / s[0] for _ in range(1500)]
    assert np.mean(r) == pytest.approx(pareto_limit(2.0), abs=4 * np.std(r) / np.sqrt(len(r)) + 2e-3)
