"""Dataset-specific checks for electricity (NYISO zonal real-time LBMP, one zone-day per batch)."""
import numpy as np
import pandas as pd
import pytest

from secretary import datasets as D
from secretary.datasets import electricity as E

HIST_BATCHES, TEST_BATCHES = 2828, 2875           # documented in results/datasets/electricity/card.md
FLOOR_HIST_BATCHES, FLOOR_TEST_BATCHES = 2904, 2908


@pytest.fixture(scope="module")
def main():
    return D.load("electricity", seed=0)


@pytest.fixture(scope="module")
def floored():
    return D.load("electricity", seed=0, floor=1.0)


@pytest.fixture(scope="module")
def raw():
    r, _ = E.raw_hourly()
    return r


def _jitter_bound(v):
    return 1e-6 * np.maximum(np.abs(v), 1.0)


# ----------------------------------------------------------------------------- counts and shape
def test_batch_counts_and_n(main):
    rep = D.validate(main)
    assert rep["history_batches"] == HIST_BATCHES and rep["test_batches"] == TEST_BATCHES
    sizes = main.df.groupby("batch_id").size()
    assert (sizes == 24).all()
    assert (main.df.groupby("batch_id").hour.apply(lambda h: sorted(h) == list(range(24)))).all()
    vc = main.meta["value_changes"]
    kept = vc["zone_days_in_period"] - vc["zone_days_dropped_dst"] - vc["zone_days_dropped_incomplete"] \
        - vc["zone_days_dropped_nonpositive"]
    assert kept == HIST_BATCHES + TEST_BATCHES


def test_batch_ids_times_and_split(main):
    df = main.df
    assert np.allclose(df.t, (df.hour + 0.5) / 24)
    code = df.batch_id.str.rsplit("-", n=3).str[0]
    assert (code == df.zone).all() and (df.batch_id.str[-10:] == df.batch_start).all()
    d = pd.to_datetime(df.batch_start)
    assert (df.split == np.where(d <= pd.Timestamp(E.HISTORY[1]), "history", "test")).all()
    assert d.min() >= pd.Timestamp(E.HISTORY[0]) and d.max() <= pd.Timestamp(E.TEST[1])


def test_dst_days_dropped(main, raw):
    rt = raw[raw.kind == "rt"]
    n = rt.groupby(["zone", "date"]).size()
    odd = n[n != 24].reset_index()
    odd = odd[(odd.date >= E.HISTORY[0]) & (odd.date <= E.TEST[1])]
    assert len(odd) == main.meta["value_changes"]["zone_days_dropped_dst"] == 32   # 4 zones x 2 x 4 years
    ids = set(odd.zone + "-" + odd.date.dt.strftime("%Y-%m-%d"))
    assert not ids & set(main.df.batch_id)


# ----------------------------------------------------------------------------- predictor timing and content
@pytest.mark.parametrize("p", ["persist", "seasonal", "dayahead", "lgbm"])
def test_predictions_issued_before_the_day_starts(main, p):
    df = main.df
    issued = pd.to_datetime(df[f"issued_{p}"])
    start = pd.to_datetime(df.batch_start)
    assert (issued <= start).all()
    hour_start = start + pd.to_timedelta(df.hour, unit="h")
    assert (issued <= hour_start).all() and (issued < hour_start + pd.Timedelta(hours=1)).all()
    assert "issued" in main.meta["predictors"][p]


def test_rule_and_external_predictions_recomputed_from_raw(main, raw):
    """persist = yesterday same hour, seasonal = mean of the 28 previous days same hour, dayahead =
    the published DAM price; all from the archive rows only (nothing from the decision day)."""
    df = main.df
    rt = raw[raw.kind == "rt"].groupby(["zone", "date", "hour"]).lbmp.mean()
    da = raw[raw.kind == "da"].groupby(["zone", "date", "hour"]).lbmp.mean()
    rng = np.random.default_rng(1)
    sample = df.iloc[rng.choice(len(df), 400, replace=False)]
    for _, r in sample.iterrows():
        day = pd.Timestamp(r.batch_start)
        y = rt.get((r.zone, day - pd.Timedelta(days=1), r.hour), np.nan)
        exp_p = y if y > 0 else np.nan
        assert (np.isnan(exp_p) and np.isnan(r.pred_persist)) or r.pred_persist == pytest.approx(exp_p)
        prev = [rt.get((r.zone, day - pd.Timedelta(days=k), r.hour), np.nan) for k in range(1, 29)]
        m = np.nanmean(prev)
        if np.isfinite(m) and m > 0 and np.isfinite(prev).sum() >= 24:
            assert r.pred_seasonal == pytest.approx(m)
        d = da[(r.zone, day, r.hour)]
        assert r.dayahead_raw == pytest.approx(d)
        assert (d <= 0 and np.isnan(r.pred_dayahead)) or r.pred_dayahead == pytest.approx(d)


def test_lgbm_reproduced_by_retraining_on_history_only(main, raw):
    """Refit LightGBM with test-period real-time prices removed from the raw data entirely: the
    model cannot see them, and its predictions must equal pred_lgbm."""
    import lightgbm as lgb
    cut = raw[~((raw.kind == "rt") & (raw.date > pd.Timestamp(E.HISTORY[1])))]
    feat_hist = E._features(cut)
    tr = feat_hist[(feat_hist.date >= E.HISTORY[0]) & (feat_hist.date <= E.HISTORY[1])
                   & (feat_hist.n_rt_rows == 24) & feat_hist.rt.notna()]
    assert tr.date.max() <= pd.Timestamp(main.meta["predictors"]["lgbm"]["train_end"])
    assert pd.Timestamp(main.meta["predictors"]["lgbm"]["train_end"]) < pd.Timestamp(E.TEST[0])
    m = lgb.LGBMRegressor(**E.LGBM_PARAMS).fit(tr[E.LGBM_FEATURES], tr.rt, categorical_feature=["zone_code"])
    full = E._features(raw)                       # features for test days (use only earlier days)
    full = full.assign(batch_id=full.zone + "-" + full.date.dt.strftime("%Y-%m-%d"))
    test = main.df[main.df.split == "test"].merge(full, on=["batch_id", "hour"], suffixes=("", "_f"))
    assert len(test) == (main.df.split == "test").sum()
    pred = m.predict(test[E.LGBM_FEATURES])
    exp = np.where(pred > 0, pred, np.nan)
    np.testing.assert_allclose(test.pred_lgbm.to_numpy(), exp, rtol=1e-9, atol=1e-9)
    assert main.meta["predictors"]["lgbm"]["kind"] == "fitted"
    assert main.meta["predictors"]["lgbm"]["trained_on"] == "history"


# ----------------------------------------------------------------------------- value changes
def test_main_values_unchanged_except_tie_noise(main):
    df = main.df
    assert (df.value_raw > 0).all() and not df.floored.any()
    diff = (df.value - df.value_raw).to_numpy()
    tied = df.tie_jitter.to_numpy()
    assert np.all(diff[~tied] == 0)
    assert np.all((diff[tied] >= 0) & (diff[tied] <= _jitter_bound(df.value_raw.to_numpy()[tied])))
    had_ties = df.groupby("batch_id").value_raw.apply(lambda x: x.duplicated().any())
    assert (df.groupby("batch_id").tie_jitter.first() == had_ties).all()
    assert main.meta["value_changes"]["share_batches_tie_jitter"] == pytest.approx(had_ties.mean())
    for p in main.predictors:
        x = df[f"pred_{p}"]
        assert (x.dropna() > 0).all()


def test_floor_config(floored, main):
    df = floored.df
    rep = D.validate(floored)
    assert rep["history_batches"] == FLOOR_HIST_BATCHES and rep["test_batches"] == FLOOR_TEST_BATCHES
    vc = floored.meta["value_changes"]
    assert FLOOR_HIST_BATCHES + FLOOR_TEST_BATCHES == vc["zone_days_in_period"] - vc["zone_days_dropped_dst"] \
        - vc["zone_days_dropped_incomplete"]
    assert set(main.df.batch_id) < set(df.batch_id)
    base = np.maximum(df.value_raw.to_numpy(), 1.0)
    diff = df.value.to_numpy() - base
    tied = df.tie_jitter.to_numpy()
    assert np.all(diff[~tied] == 0) and np.all((diff >= 0) & (diff <= _jitter_bound(base)))
    assert (df.floored == (df.value_raw < 1.0)).all()
    assert vc["share_hours_floored"] == pytest.approx(df.floored.mean()) and df.floored.any()
    for p in floored.predictors:
        x = df[f"pred_{p}"].dropna()
        assert (x >= 1.0).all()
    np.testing.assert_allclose(df.pred_dayahead, np.maximum(df.dayahead_raw, 1.0))
    # the lgbm model does not depend on the config: same predictions where both are positive
    m = df.merge(main.df[["batch_id", "hour", "pred_lgbm"]], on=["batch_id", "hour"], suffixes=("", "_main"))
    ok = m.pred_lgbm_main.notna()
    np.testing.assert_allclose(m.pred_lgbm[ok], np.maximum(m.pred_lgbm_main[ok], 1.0))
