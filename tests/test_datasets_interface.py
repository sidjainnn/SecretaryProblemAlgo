"""Shared checks that every registered dataset must pass (modules are auto-discovered, so a new
dataset module is tested here without editing this file), plus the Task 0 reproduction test for
the markets and LLM wrappers."""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from secretary import datasets as D
from secretary.evaluate import cutoff_expected

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = D.names()


@pytest.fixture(scope="module", params=NAMES)
def table(request):
    return D.load(request.param, seed=0)


def test_registry_discovers_markets_and_llm():
    assert {"markets", "llm"} <= set(NAMES)


def test_validate_passes(table):
    rep = D.validate(table)
    assert rep["test_batches"] > 0 and rep["batches"] == rep["test_batches"] + rep["history_batches"]


def test_splits_are_whole_batches_in_time_order(table):
    g = table.df.groupby("batch_id").agg(s=("split", "first"), start=("batch_start", "first"))
    g["start"] = pd.to_datetime(g.start)
    if (g.s == "history").any():
        assert g[g.s == "history"].start.max() < g[g.s == "test"].start.min()


def test_fitted_predictors_trained_before_test(table):
    first_test = pd.to_datetime(table.df[table.df.split == "test"].batch_start).min()
    for p, info in table.meta["predictors"].items():
        if info["kind"] == "fitted":
            assert info["trained_on"] == "history"
            assert pd.Timestamp(info["train_end"]) <= first_test


def test_values_positive_distinct_and_t_in_unit_interval(table):
    df = table.df
    assert (df.value > 0).all() and df.t.between(0, 1).all()
    assert not df.groupby("batch_id").value.apply(lambda x: x.duplicated().any()).any()


def test_cached_sources_match_recorded_hash(table):
    assert D.verify_sources(table.meta) == []
    for s in table.meta["sources"]:
        assert s["url"].startswith("http") and len(s["sha256"]) == 64


def test_loader_is_deterministic(table):
    again = D.load(table.meta["name"], seed=0)
    pd.testing.assert_frame_equal(table.df.reset_index(drop=True), again.df.reset_index(drop=True))


# ----------------------------------------------------------------------------- validator rejects bad tables
def _toy():
    df = pd.DataFrame({"batch_id": ["a", "a", "b", "b"],
                       "batch_start": ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"],
                       "t": [0.1, 0.5, 0.2, 0.9], "value": [1.0, 2.0, 3.0, 4.0],
                       "split": ["history", "history", "test", "test"], "pred_x": [1.1, 2.1, 2.9, 4.2]})
    meta = {"name": "toy", "description": "", "value_definition": "", "order": "random",
            "sources": [], "predictors": {"x": {"description": "", "kind": "fitted",
                                                "trained_on": "history", "train_end": "2020-01-01"}}}
    return D.DatasetTable(df, meta)


def test_validator_accepts_toy():
    D.validate(_toy())


@pytest.mark.parametrize("breaker,msg", [
    (lambda t: t.df.__setitem__("value", [1.0, 0.0, 3.0, 4.0]), "values"),
    (lambda t: t.df.__setitem__("t", [0.1, 1.5, 0.2, 0.9]), "t must"),
    (lambda t: t.df.__setitem__("split", ["test", "test", "history", "history"]), "not before"),
    (lambda t: t.df.__setitem__("split", ["history", "test", "test", "test"]), "spans both"),
    (lambda t: t.meta["predictors"]["x"].__setitem__("train_end", "2020-06-01"), "train_end"),
    (lambda t: t.meta["predictors"]["x"].__setitem__("trained_on", "all"), "trained_on"),
    (lambda t: t.df.__setitem__("value", [1.0, 1.0, 3.0, 4.0]), "tied"),
    (lambda t: t.df.__setitem__("pred_x", [1.1, -2.0, 2.9, 4.2]), "pred_x"),
    (lambda t: t.meta.pop("order"), "order"),
])
def test_validator_rejects(breaker, msg):
    t = _toy()
    breaker(t)
    with pytest.raises(D.DatasetError, match=msg):
        D.validate(t)


def test_break_ties_makes_distinct_and_is_reproducible():
    v = np.array([3.0, 3.0, 1.0, 1.0])
    a = D.break_ties(v, np.random.default_rng(1))
    b = D.break_ties(v, np.random.default_rng(1))
    assert len(set(a)) == 4 and np.array_equal(a, b) and np.allclose(a, v, atol=1e-5)


# ----------------------------------------------------------------------------- Task 0 reproduction
def _frozen_sha(df):
    return hashlib.sha256(df.to_csv(index=False, float_format="%.10g").encode()).hexdigest()


@pytest.fixture(scope="module")
def task0():
    meta = json.load(open(os.path.join(ROOT, "results/task0/meta.json")))
    summ = pd.read_csv(os.path.join(ROOT, "results/task0/fixed_batch_summary.csv"))
    return meta, summ


def _legacy_frame(tb, extra):
    df = tb.df
    out = pd.DataFrame({"batch": df.batch_id.values, "is_train": (df.split == "history").values,
                        "t": df.t.values})
    for c in extra:
        out[c] = df[c].values
    return out


def test_markets_wrapper_reproduces_task0_batches(task0):
    tb = D.load("markets", seed=task0[0]["data_seed"])
    f = _legacy_frame(tb, []).assign(actual=tb.df.value.values, pred_provided=tb.df.pred_provided.values)
    assert _frozen_sha(f) == task0[0]["manifold_batches_sha256"]


def test_llm_wrapper_reproduces_task0_batches(task0):
    tb = D.load("llm", seed=task0[0]["data_seed"])
    f = _legacy_frame(tb, ["ContextTokens"]).assign(actual=tb.df.value.values, pred_lgbm=tb.df.pred_lgbm.values)
    assert _frozen_sha(f) == task0[0]["llm_batches_sha256"]


@pytest.mark.parametrize("name", ["markets", "llm"])
def test_wrapper_reproduces_task0_dynkin_expectation(task0, name):
    """Dynkin's exact expectation over random orders on the wrapped test batches equals the Task 0
    'expected over random orders' row (ratio of sums and mean of per-batch ratios)."""
    tb = D.load(name, seed=task0[0]["data_seed"])
    vals, maxes, ratios = [], [], []
    for _, g in tb.batches("test"):
        v = g.value.to_numpy()
        e = cutoff_expected(v, 1 / np.e)["value"]
        vals.append(e); maxes.append(v.max()); ratios.append(e / v.max())
    row = task0[1].query("dataset == @name and algorithm == 'dynkin' and order == 'expected over random orders'").iloc[0]
    assert sum(vals) / sum(maxes) == pytest.approx(row.ratio_of_sums, abs=1e-9)
    assert np.mean(ratios) == pytest.approx(row.mean_batch_ratio, abs=1e-9)
