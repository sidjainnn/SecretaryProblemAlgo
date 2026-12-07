import csv
import math

import numpy as np
import pytest

from secretary import generators as g
from secretary.algorithms import FujiiYoshida, FujiiYoshidaRefined, Karisani, Prophet, median_of_max
from secretary.core import Instance, run, sample_times
from secretary.evaluate import exact, expected_max, monte_carlo, stochastic
from secretary.switchlog import SCHEMA, rows_for_instance, write_csv


def test_fy_equals_karisani_with_gamma_delta_one():
    fy = FujiiYoshida()
    ka = Karisani(theta=fy.theta, tau=fy.tau, gamma=1.0, delta=1.0, name="k11")
    rng = np.random.default_rng(0)
    for e in (0.2, 0.7, 1.4):
        for n in (3, 5, 6):
            inst = g.random_error(n, e, rng)
            assert exact(fy, inst).mean == pytest.approx(exact(ka, inst).mean, abs=1e-14)


def test_cosp_pins_ihat_at_beta():
    alg = Karisani.cosp()
    inst = g.random_error(8, 0.5, np.random.default_rng(1))
    for s in range(20):
        t = sample_times(alg, inst, np.random.default_rng(s))
        assert t[inst.i_hat] == 0.64
    assert Karisani.rosp().fixed_times(inst.vhat) == {}


@pytest.mark.parametrize("name", list(g.DETERMINISTIC))
def test_generators_exact_eps_and_distinct(name):
    rng = np.random.default_rng(2)
    for e in (0.0, 0.25, 0.63, 0.9) + ((1.0, 2.5) if name not in ("hard_underpredicted_best", "fy_adversarial") else ()):
        for n in (2, 10, 100):
            inst = g.DETERMINISTIC[name](n, e, rng)
            assert abs(inst.eps - e) <= 1e-9
            assert len(np.unique(inst.v)) == n and len(np.unique(inst.vhat)) == n


def test_irrelevant_bad_prediction_structure():
    inst = g.irrelevant_bad_prediction(10, 0.9, np.random.default_rng(3))
    j = int(np.argmin(inst.v))
    errs = inst.errors
    assert errs[j] == pytest.approx(0.9) and np.all(np.delete(errs, j) == 0)
    assert inst.i_hat == inst.i_star and inst.eps_refined == 0.0
    # refined FY never switches here; original FY switches whenever j arrives before ihat
    assert exact(FujiiYoshidaRefined(), g.irrelevant_bad_prediction(6, 0.9, np.random.default_rng(3))).mean == 1.0


def test_hard_family_blind_trust_near_consistency():
    inst = g.hard_underpredicted_best(10, 0.5, np.random.default_rng(4))
    assert inst.i_hat != inst.i_star
    assert inst.v[inst.i_hat] / inst.v_star == pytest.approx((1 - 0.5) / 1.5 * 1.001)


def test_switch_log_rows_match_schema(tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for alg in (FujiiYoshida(), FujiiYoshidaRefined(), Karisani.rosp(), Karisani.cosp()):
        inst = g.random_error(12, 0.9, rng)
        rows += rows_for_instance(alg, inst, 30, seed=7, prefix="test", generator=inst.name, batch_id=0)
    p = write_csv(rows, str(tmp_path / "sim_test.csv"))
    with open(p) as f:
        r = csv.reader(f)
        assert next(r) == SCHEMA
        body = list(r)
    assert len(body) == len(rows)
    sw = [x for x in rows if x["switched"] == 1]
    assert sw, "expected some switches at err=0.9"
    for x in sw:
        assert x["trigger_error"] > 0.646 - 0.1   # above each algorithm's switch level
        assert 1 <= x["trigger_rank"] <= 12
        assert x["ihat_arrived_before_switch"] == 0   # structural for these algorithms
    for x in rows:
        assert 0 <= x["ratio"] <= 1 + 1e-12 and 0 < x["ratio_without_switch"] <= 1


def test_switch_rows_ratio_consistent_with_run():
    alg = Karisani.rosp()
    inst = g.hard_underpredicted_best(6, 0.8, np.random.default_rng(6))
    rows = rows_for_instance(alg, inst, 200, seed=3, prefix="t", generator="h", batch_id=0)
    m = np.mean([r["ratio"] for r in rows])
    ex = exact(alg, inst).mean
    se = np.std([r["ratio"] for r in rows], ddof=1) / math.sqrt(len(rows))
    assert abs(m - ex) <= 4 * se + 1e-12


def test_prophet_threshold_is_median_of_max():
    fam = g.stochastic_from_dists(8, 0.6, np.random.default_rng(7))
    T = median_of_max(fam.dists)
    assert np.prod([d.cdf(T) for d in fam.dists]) == pytest.approx(0.5, abs=1e-9)


def test_expected_max_matches_sampling():
    fam = g.stochastic_from_dists(6, 0.5, np.random.default_rng(8))
    rng = np.random.default_rng(9)
    draws = np.array([[d.rvs(random_state=rng) for d in fam.dists] for _ in range(40000)]).max(1)
    assert expected_max(fam.dists) == pytest.approx(draws.mean(), abs=4 * draws.std() / 200)


@pytest.mark.parametrize("err,point", [(0.3, "mean"), (1.0, "median"), (0.6, "sample")])
def test_prophet_at_least_half_of_emax(err, point):
    fam = g.stochastic_from_dists(10, err, np.random.default_rng(10), point=point)
    est = stochastic(Prophet(), fam, 4000, seed=11)
    assert est.hi >= 0.5          # Samuel-Cahn: E[ALG] >= E[max]/2
    assert "LogNormal" in est.dist_source and "stochastic benchmark" in est.label


def test_prophet_requires_distributions():
    inst = g.random_error(5, 0.3, np.random.default_rng(12))
    with pytest.raises(ValueError):
        run(Prophet(), inst, np.linspace(0.1, 0.9, 5))


def test_instance_validation():
    with pytest.raises(ValueError):
        Instance([1.0, 1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        Instance([1.0, 0.0], [1.0, 2.0])
    inst = Instance([1.0, 2.0, 4.0], [1.5, 2.0, 1.0])
    assert inst.eps == pytest.approx(0.75) and inst.i_hat == 1 and inst.i_star == 2
    assert inst.eps_refined == pytest.approx(max(1 - 2.0 / 4.0, 2.0 / 2.0 - 1))


def test_fast_sampler_matches_distributions():
    from scipy import stats as st
    fam = g.stochastic_from_dists(4, 0.7, np.random.default_rng(13))
    rng = np.random.default_rng(14)
    draws = np.array([fam.draw(rng).v for _ in range(4000)])
    for i, d in enumerate(fam.dists):
        assert st.kstest(draws[:, i], d.cdf).pvalue > 0.001
