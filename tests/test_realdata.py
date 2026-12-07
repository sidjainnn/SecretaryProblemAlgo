"""Real-data pipeline checks. Skipped when the raw data is not in data/ (it is gitignored)."""
import os

import numpy as np
import pytest

from secretary import realdata as R
from secretary.algorithms import Karisani, Prophet
from secretary.core import Instance, run

HAVE_PM = os.path.exists(os.path.join(R.DATA_DIR, "manifold.zip"))


@pytest.mark.skipif(not HAVE_PM, reason="Manifold data not downloaded")
def test_manifold_batches_match_meeting4():
    """Same batches, arrival times and jittered values as secretary_batches.py, and the
    Karisani ROSP plug-in gives the same expected value as its musco_alg1 on every test batch."""
    import secretary_batches as SB
    SB.DATA_DIR = R.DATA_DIR
    SB.rng = np.random.default_rng(0)
    pm = SB.load_pm()
    res, T, pmj = SB.run(pm)
    mine = R.load_all(0, with_llm=False)["manifold"]
    a = pmj.sort_values(["batch", "t"]).reset_index(drop=True)
    b = mine.sort_values(["batch", "t"]).reset_index(drop=True)
    assert (a.batch == b.batch).all() and np.array_equal(a.t.values, b.t.values)
    assert np.array_equal(a.actual.values, b.actual.values)
    assert np.array_equal(a.predicted.values, b.pred_provided.values)
    alg = Karisani.rosp()
    for (bid, g), r in zip(b[~b.is_train].groupby("batch", sort=True), res.itertuples()):
        assert bid == r.batch
        out = run(alg, Instance(g.actual.values, g.pred_provided.values), g.t.values)
        assert out.expected_value == pytest.approx(r.musco, rel=1e-12)
        assert int(out.switched) == r.musco_switched


def test_scaled_empirical_and_prophet_threshold():
    ratios = np.sort(np.random.default_rng(0).lognormal(0, 0.5, 2000))
    m = R.fit_residual_model(ratios * 10, np.full(2000, 10.0), "residual_global", "test")
    preds = np.array([5.0, 10.0, 20.0, 40.0])
    d = m.dists(preds)
    assert d[2].cdf(20.0 * np.median(ratios)) == pytest.approx(0.5, abs=1e-3)
    assert d[1].ppf(0.5) == pytest.approx(10 * np.quantile(ratios, 0.5, method="inverted_cdf"))
    inst = Instance(preds * 1.01, preds, d, "test")
    p = Prophet()
    run(p, inst, np.array([0.1, 0.2, 0.3, 0.4]))
    prod = np.prod([x.cdf(p.T) for x in d])
    assert abs(prod - 0.5) <= 4 / len(ratios) + 1e-9          # step CDF: within one jump of 1/2


def test_binned_residual_model_uses_bins():
    rng = np.random.default_rng(1)
    pred = rng.uniform(1, 100, 5000)
    actual = pred * np.where(pred > 50, 2.0, 0.5) * rng.uniform(0.99, 1.01, 5000)
    m = R.fit_residual_model(actual, pred, "residual_binned", "test", n_bins=4)
    lo, hi = m.dists(np.array([10.0, 90.0]))
    assert lo.ppf(0.5) == pytest.approx(5.0, rel=0.02)
    assert hi.ppf(0.5) == pytest.approx(180.0, rel=0.02)


HAVE_LLM = os.path.exists(os.path.join(R.DATA_DIR, "azure_conv_1week.csv"))


@pytest.mark.slow
@pytest.mark.skipif(not (HAVE_PM and HAVE_LLM), reason="real data not downloaded")
def test_llm_batches_match_meeting4():
    """LLM batches, jittered values and the LightGBM predictor match secretary_batches.py when
    both run Manifold then LLM on one rng seeded 0 (the Meeting 4 order)."""
    import secretary_batches as SB
    SB.DATA_DIR = R.DATA_DIR
    SB.rng = np.random.default_rng(0)
    SB.run(SB.load_pm())
    res, T, llmj = SB.run(SB.load_llm())
    mine = R.load_all(0, with_llm=True)["llm"]
    a = llmj.sort_values(["batch", "t"]).reset_index(drop=True)
    b = mine.sort_values(["batch", "t"]).reset_index(drop=True)
    assert len(a) == len(b) and np.array_equal(a.t.values, b.t.values)
    assert np.array_equal(a.actual.values, b.actual.values)
    assert np.allclose(a.predicted.values, b.pred_lgbm.values, rtol=1e-9)
    alg = Karisani.rosp()
    for (bid, g), r in zip(b[~b.is_train].groupby("batch", sort=True), res.itertuples()):
        out = run(alg, Instance(g.actual.values, g.pred_lgbm.values), g.t.values)
        assert out.expected_value == pytest.approx(r.musco, rel=1e-9)
