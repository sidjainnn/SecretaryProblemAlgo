"""Each scenario transform does exactly what it says: the intended eps, error structure, order,
batch size or missingness, and never mutates its input."""
import numpy as np
import pandas as pd
import pytest

from secretary import scenarios as S
from secretary.datasets import DatasetTable


def _batch(n=20, seed=0, with_t=True):
    r = np.random.default_rng(seed)
    v = r.exponential(1.0, n) + 0.01
    vh = v * np.exp(0.2 * r.standard_normal(n))
    t = np.sort(r.random(n)) if with_t else None
    return S.Batch(v, vh, t, {"src": "test"}, "b0")


def test_batch_validation():
    with pytest.raises(ValueError):
        S.Batch([1.0, -1.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        S.Batch([1.0, 2.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        S.Batch([1.0, 2.0], [1.0, 2.0], [0.1, 1.2])
    S.Batch([1.0, 2.0], [np.nan, 2.0])          # missing predictions are allowed


@pytest.mark.parametrize("v,label", [
    ([10, 10, 1, 2], "ties_or_cap"),
    ([10, 5, 4, 3], "standout"),
    ([10, 9.8, 9.7, 1], "near_best"),
    ([100, 90, 1, 1.1, 1.2, 1.3], "heavy_tail"),
    ([10, 9, 8, 7], "middle"),
])
def test_value_shape(v, label):
    assert S.value_shape(np.array(v, float)) == label


def test_oracle_and_noisy_zero_sigma_are_exact():
    b = _batch()
    assert S.oracle(b).eps == 0
    assert S.noisy(b, 0.0, np.random.default_rng(1)).eps == pytest.approx(0, abs=1e-15)


@pytest.mark.parametrize("eps", [0.0, 0.05, 0.3, 0.63, 0.99, 1.0, 2.5])
@pytest.mark.parametrize("seed", range(5))
def test_exact_eps_hits_eps(eps, seed):
    b = S.exact_eps(_batch(seed=seed), eps, np.random.default_rng(seed))
    assert b.eps == pytest.approx(eps, abs=1e-12)
    assert np.all(b.vhat > 0)


def test_noisy_spread_matches_sigma():
    b = _batch(n=20000)
    nb = S.noisy(b, 0.5, np.random.default_rng(2))
    assert np.std(np.log(nb.vhat / nb.v)) == pytest.approx(0.5, rel=0.03)


def test_underpredict_best():
    b = S.oracle(_batch())
    u = S.underpredict_best(b, 0.4)
    assert u.vhat[u.i_star] == pytest.approx(0.6 * u.v[u.i_star])
    assert u.eps == pytest.approx(0.4)
    others = np.arange(b.n) != b.i_star
    assert np.array_equal(u.vhat[others], b.vhat[others])


def test_overpredict_ihat_makes_second_best_the_top_prediction():
    b = S.oracle(_batch())
    o = S.overpredict_ihat(b, 1.0)
    second = int(np.argsort(-b.v)[1])
    assert o.vhat[second] == pytest.approx(2 * b.v[second])
    assert o.i_hat == second and o.eps == pytest.approx(1.0)
    with pytest.raises(ValueError):
        S.overpredict_ihat(b, 1.0, target=b.i_star)


def test_irrelevant_bad_only_lowest_is_wrong():
    b = _batch()
    ir = S.irrelevant_bad(b, 3.0)
    j = int(np.argmin(b.v))
    err = ir.errors
    assert err[j] == pytest.approx(3.0) and ir.eps == pytest.approx(3.0)
    assert np.allclose(np.delete(err, j), 0)


def test_bias_preserves_ranking_and_scales():
    b = _batch()
    bb = S.bias(b, 1.3)
    assert np.allclose(bb.vhat, 1.3 * b.vhat)
    assert np.array_equal(np.argsort(bb.vhat), np.argsort(b.vhat))


def test_time_correlated_has_lag1_correlation():
    b = _batch(n=20000)
    tc = S.time_correlated(b, 0.4, 0.9, np.random.default_rng(3))
    e = np.log(tc.vhat / tc.v)[np.argsort(tc.t)]
    assert np.corrcoef(e[:-1], e[1:])[0, 1] == pytest.approx(0.9, abs=0.02)
    assert np.std(e) == pytest.approx(0.4, rel=0.05)
    with pytest.raises(ValueError):
        S.time_correlated(_batch(with_t=False), 0.4, 0.9, np.random.default_rng(0))


def test_heavy_tailed_errors_have_heavier_tails_than_normal():
    b = _batch(n=50000)
    h = S.heavy_tailed_errors(b, 0.1, 2.0, np.random.default_rng(4))
    e = np.log(h.vhat / h.v) / 0.1
    assert np.mean(np.abs(e) > 5) > 0.01            # a normal would give about 6e-7


def test_orders():
    b = _batch()
    r = np.random.default_rng(5)
    asc = S.order(b, "ascending")
    assert np.all(np.diff(asc.v[np.argsort(asc.t)]) > 0)
    desc = S.order(b, "descending")
    assert np.all(np.diff(desc.v[np.argsort(desc.t)]) < 0)
    bf = S.order(b, "best_first", r)
    assert np.argmin(bf.t) == b.i_star
    bl = S.order(b, "best_last", r)
    assert np.argmax(bl.t) == b.i_star
    assert S.order(b, "random").t is None and S.order(b, "cosp").labels["order"] == "cosp"
    assert np.array_equal(S.order(b, "real").t, b.t)
    with pytest.raises(ValueError):
        S.order(_batch(with_t=False), "real")


def test_subsample():
    b = _batch(n=50)
    s = S.subsample(b, 10, np.random.default_rng(6))
    assert s.n == 10 and set(s.v) <= set(b.v)
    i = [int(np.where(b.v == x)[0][0]) for x in s.v]
    assert np.array_equal(s.vhat, b.vhat[i]) and np.array_equal(s.t, b.t[i])
    with pytest.raises(ValueError):
        S.subsample(b, 51, np.random.default_rng(0))


def test_partial_predictions():
    b = _batch()
    k2 = S.keep_top_k(b, 2)
    assert np.sum(~np.isnan(k2.vhat)) == 2
    assert set(np.where(~np.isnan(k2.vhat))[0]) == set(np.argsort(-b.vhat)[:2])
    m = S.missing_at_random(_batch(n=5000), 0.3, np.random.default_rng(7))
    assert np.mean(np.isnan(m.vhat)) == pytest.approx(0.3, abs=0.02)


def test_to_instance_policies():
    b = S.keep_top_k(_batch(), 2)
    with pytest.raises(ValueError):
        S.to_instance(b)
    inst, keep = S.to_instance(b, fill="drop")
    assert inst.n == 2 and len(keep) == 2
    inst, keep = S.to_instance(b, fill="min_pred", rng=np.random.default_rng(0))
    assert inst.n == b.n and inst.i_hat == b.i_hat
    full = _batch()
    inst, _ = S.to_instance(full)
    assert inst.eps == pytest.approx(full.eps)


def test_transforms_do_not_mutate_input():
    b = _batch()
    v0, vh0, t0, lab0 = b.v.copy(), b.vhat.copy(), b.t.copy(), dict(b.labels)
    r = np.random.default_rng(8)
    for f in (lambda x: S.noisy(x, 0.3, r), lambda x: S.exact_eps(x, 0.5, r),
              lambda x: S.underpredict_best(x, 0.5), lambda x: S.overpredict_ihat(x, 0.5),
              lambda x: S.irrelevant_bad(x, 0.5), lambda x: S.bias(x, 2.0),
              lambda x: S.time_correlated(x, 0.3, 0.5, r), lambda x: S.heavy_tailed_errors(x, 0.1, 3, r),
              lambda x: S.order(x, "ascending"), lambda x: S.subsample(x, 5, r),
              lambda x: S.keep_top_k(x, 3), lambda x: S.missing_at_random(x, 0.5, r)):
        out = f(b)
        assert out is not b and out.labels != lab0
    assert np.array_equal(b.v, v0) and np.array_equal(b.vhat, vh0) and np.array_equal(b.t, t0)
    assert b.labels == lab0


def test_shift_split():
    df = pd.DataFrame({"batch_id": ["a", "b", "c", "d"],
                       "batch_start": ["2021-01-01", "2021-06-01", "2022-01-01", "2023-01-01"],
                       "t": [.5] * 4, "value": [1.0, 2, 3, 4], "split": ["history"] * 2 + ["test"] * 2,
                       "pred_x": [1.0, 2, 3, 4]})
    tb = DatasetTable(df, {"name": "toy"})
    s = S.shift_split(tb, ("2021-01-01", "2021-03-01"), ("2022-06-01", "2024-01-01"))
    assert list(s.df.batch_id) == ["a", "d"] and list(s.df.split) == ["history", "test"]
    with pytest.raises(ValueError):
        S.shift_split(tb, ("2021-01-01", "2023-01-01"), ("2022-01-01", "2024-01-01"))


def test_from_frame_sorts_by_t():
    g = pd.DataFrame({"value": [3.0, 1.0, 2.0], "t": [0.9, 0.1, 0.5], "pred_p": [3.1, 0.9, 2.2]})
    b = S.from_frame(g, "p", "x")
    assert list(b.v) == [1.0, 2.0, 3.0] and b.labels["order"] == "real"
