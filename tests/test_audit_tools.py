"""Exact cutoff-rule formulas and the paired bootstrap."""
import math

import numpy as np
import pandas as pd
import pytest

from secretary.algorithms import Dynkin
from secretary.core import Instance
from secretary.evaluate import cutoff_expected, cutoff_rank_probs, exact, threshold_expected
from secretary.stats import paired_bootstrap, seed_interval, three_metrics


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("tau", [1 / math.e, 0.33, 0.1, 0.6])
def test_cutoff_formula_matches_exact_evaluator(n, tau):
    rng = np.random.default_rng(n)
    v = rng.permutation(np.arange(1, n + 1) ** 1.7 + rng.random(n) * 0.1)
    inst = Instance(v, v * 1.0 + np.arange(n) * 1e-3)
    e = exact(Dynkin(tau), inst)
    c = cutoff_expected(v, tau)
    assert c["ratio"] == pytest.approx(e.mean, abs=1e-10)
    assert c["p_best"] == pytest.approx(e.p_best, abs=1e-10)


def test_cutoff_no_hire_probability_is_tau():
    for n in (1, 10, 500):
        assert 1 - cutoff_rank_probs(n, 0.37).sum() == pytest.approx(0.37, abs=1e-10)


def test_threshold_expected():
    r = threshold_expected([1.0, 5.0, 3.0, 10.0], 4.0)
    assert r["value"] == pytest.approx(7.5) and r["p_best"] == pytest.approx(0.5)
    assert threshold_expected([1.0, 2.0], 9.0)["value"] == 0.0


def test_paired_bootstrap_detects_shift_and_noise():
    rng = np.random.default_rng(0)
    vmax = rng.uniform(1, 2, 200)
    base = vmax * rng.uniform(0.3, 0.9, 200)
    a = pd.DataFrame({"batch": range(200), "vmax": vmax, "value": base + 0.1 * vmax, "p_best": 0.5})
    b = pd.DataFrame({"batch": range(200), "vmax": vmax, "value": base, "p_best": 0.4})
    r = paired_bootstrap(a, b, "mean_batch_ratio", n_boot=2000)
    assert r["diff"] == pytest.approx(0.1) and r["lo"] > 0.09 and not r["within_noise"]
    c = b.assign(value=b.value * (1 + rng.normal(0, 1e-3, 200)))
    assert paired_bootstrap(c, b, "ratio_of_sums", n_boot=2000)["within_noise"]
    assert three_metrics(b)["p_best"] == pytest.approx(0.4)
    assert seed_interval([1, 2, 3])["mean"] == 2
