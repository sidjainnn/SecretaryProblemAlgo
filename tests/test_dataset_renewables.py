"""Dataset-specific checks for renewables (wind) and renewables_solar (Elia Open Data)."""
import os
import time

import numpy as np
import pandas as pd
import pytest

from secretary import datasets as D
from secretary.datasets import renewables as R


@pytest.fixture(scope="module")
def wind():
    return D.load("renewables", seed=0)


@pytest.fixture(scope="module")
def solar():
    return D.load("renewables_solar", seed=0)


def _counts(tb):
    g = tb.df.groupby("batch_id").agg(split=("split", "first"), n=("value", "size"))
    return int((g.split == "history").sum()), int((g.split == "test").sum()), g.n


# ----------------------------------------------------------------------------- batch counts and n
def test_wind_batch_counts_and_n(wind):
    h, t, n = _counts(wind)
    assert (h, t) == (717, 364)
    assert (n == 96).all()
    s = wind.meta["batch_stats"]
    assert s["days_total"] == 1096 and s["days_dropped_dst"] == 6 and s["days_dropped_incomplete"] == 0
    assert s["days_dropped_nonpositive_or_missing"] == 9
    assert h + t == 1096 - 6 - 9


def test_solar_batch_counts_and_n(solar):
    h, t, n = _counts(solar)
    assert (h, t) == (726, 364)
    assert (int(n.min()), float(n.median()), int(n.max())) == (31, 49.0, 68)
    assert h + t == 1096 - 6


def test_kind_config_and_registered_solar_agree(solar):
    again = D.load("renewables", seed=0, kind="solar")
    pd.testing.assert_frame_equal(solar.df, again.df)


def test_split_by_year_and_batch_ids(wind, solar):
    for tb, kind in ((wind, "wind"), (solar, "solar")):
        df = tb.df
        year = pd.to_datetime(df.batch_start).dt.year
        assert ((year == 2024) == (df.split == "test")).all()
        assert year.min() == 2022 and year.max() == 2024
        assert (df.batch_id == kind + "-" + df.batch_start).all()


def test_arrival_times_are_chronological_quarters(wind, solar):
    for tb in (wind, solar):
        df = tb.df
        assert np.allclose(df.t, (df.quarter + 0.5) / 96)
        assert tb.meta["order"] == "chronological"
        # quarter index matches the local clock time
        local = pd.to_datetime(df.datetime_utc, utc=True).dt.tz_convert("Europe/Brussels")
        assert (local.dt.hour * 4 + local.dt.minute // 15 == df.quarter).all()
        assert (local.dt.strftime("%Y-%m-%d") == df.batch_start).all()


# ----------------------------------------------------------------------------- values
def test_no_value_changed_except_tie_breaking(wind, solar):
    for tb in (wind, solar):
        df = tb.df
        tied = df.groupby("batch_id").measured_mw.transform(lambda x: x.duplicated(keep=False).any())
        assert (df.value[~tied] == df.measured_mw[~tied]).all()
        diff = (df.value[tied] - df.measured_mw[tied]).to_numpy()
        assert np.all(diff >= 0) and np.all(diff < 1e-6 * np.maximum(df.measured_mw[tied].abs(), 1))
        n_tied = df[tied].batch_id.nunique()
        assert n_tied == tb.meta["value_changes"]["tied_batches"]
        assert tb.meta["value_changes"]["share_batches_with_ties"] == pytest.approx(n_tied / df.batch_id.nunique())


def test_measured_matches_raw_files(wind, solar):
    """measured_mw is the raw Elia value: wind = sum of the 5 segments, solar = region Belgium."""
    raw = pd.read_csv(os.path.join(D.ROOT, wind.meta["sources"][1]["file"]), sep=";", encoding="utf-8-sig")
    raw["datetime"] = pd.to_datetime(raw.datetime, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    day = wind.df[wind.df.batch_id == "wind-2023-07-14"]
    tot = raw.groupby("datetime").measured.sum()
    assert np.allclose(day.measured_mw.to_numpy(), tot.loc[day.datetime_utc].to_numpy())
    raw = pd.read_csv(os.path.join(D.ROOT, solar.meta["sources"][1]["file"]), sep=";", encoding="utf-8-sig")
    raw["datetime"] = pd.to_datetime(raw.datetime, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    day = solar.df[solar.df.batch_id == "solar-2023-07-14"]
    assert np.allclose(day.measured_mw.to_numpy(), raw.set_index("datetime").measured.loc[day.datetime_utc].to_numpy())


def test_wind_drops_whole_days_with_nonpositive_values():
    srcs = R.sources("wind")
    q = R.quarters("wind", srcs)
    q = q[q.quarters_in_day == 96]
    bad = q.groupby("date").measured.apply(lambda x: bool((x.isna() | (x <= 0)).any()))
    tb = D.load("renewables", seed=0)
    kept = set(tb.df.batch_start)
    assert kept == set(bad[~bad].index)


def test_solar_daylight_filter(solar):
    df = solar.df
    assert (df.measured_mw > 0).all() and (df.pred_dayahead > 0).all()
    q = R.quarters("solar", R.sources("solar"))
    q = q[q.quarters_in_day == 96]
    day = q[(q.measured > 0) & (q.dayahead > 0)]
    expected = day.groupby("date").size()
    got = df.groupby("batch_start").size()
    pd.testing.assert_series_equal(got.sort_index(), expected.sort_index(), check_names=False)


def test_dst_days_dropped(wind, solar):
    dst = {"2022-03-27", "2022-10-30", "2023-03-26", "2023-10-29", "2024-03-31", "2024-10-27"}
    for tb in (wind, solar):
        assert not dst & set(tb.df.batch_start)


# ----------------------------------------------------------------------------- predictors
def test_predictor_metadata(wind, solar):
    for tb in (wind, solar):
        p = tb.meta["predictors"]
        assert [k for k in p] == ["persist", "weekahead", "dayahead", "lgbm", "intraday"]
        assert p["persist"]["kind"] == "rule" and p["lgbm"]["kind"] == "fitted"
        assert all(p[k]["kind"] == "external" for k in ("weekahead", "dayahead", "intraday"))
        assert p["intraday"]["known_at_decision"] is False
        assert "not available at decision time for later quarters" in p["intraday"]["description"]
        assert all(p[k]["known_at_decision"] for k in ("persist", "weekahead", "dayahead", "lgbm"))
        assert "6 PM" in p["dayahead"]["description"]
        assert p["lgbm"]["train_end"] == "2024-01-01"
        assert p["lgbm"]["train_end"] <= tb.df[tb.df.split == "test"].batch_start.min()


def test_persist_is_yesterdays_measured(wind):
    df = wind.df
    q = R.quarters("wind", R.sources("wind"))
    q = q[q.quarters_in_day == 96].set_index(["date", "quarter"]).measured
    yday = (pd.to_datetime(df.batch_start) - pd.Timedelta("1D")).dt.strftime("%Y-%m-%d")
    exp = q.reindex(pd.MultiIndex.from_arrays([yday, df.quarter])).to_numpy()
    exp = np.where(exp > 0, exp, np.nan)
    np.testing.assert_allclose(df.pred_persist.to_numpy(), exp, equal_nan=True)


@pytest.mark.parametrize("kind,name", [("wind", "renewables"), ("solar", "renewables_solar")])
def test_lgbm_reproduced_from_history_only(kind, name):
    """Retrain with the test days removed from the input entirely: same predictions."""
    tb = D.load(name, seed=0)
    d = R.add_persist(R.quarters(kind, R.sources(kind)))
    c, _ = R.candidates(d, kind)
    hist = c[pd.to_datetime(c.date).dt.year < 2024]
    assert hist.date.max() < tb.meta["predictors"]["lgbm"]["train_end"]
    model = R.fit_lgbm(hist.copy())
    pred = model.predict(c[R.LGBM_FEATURES].astype(float))
    pred = np.where(pred > 0, pred, np.nan)
    np.testing.assert_allclose(tb.df.pred_lgbm.to_numpy(), pred, rtol=1e-12, equal_nan=True)


def test_lgbm_does_not_depend_on_test_rows(wind):
    """Perturbing every test value and refitting on history changes nothing."""
    d = R.add_persist(R.quarters("wind", R.sources("wind")))
    c, _ = R.candidates(d, "wind")
    test = pd.to_datetime(c.date).dt.year >= 2024
    c2 = c.copy()
    c2.loc[test, "measured"] *= 3.0
    m = R.fit_lgbm(c2[~test])
    pred = np.where((p := m.predict(c[R.LGBM_FEATURES].astype(float))) > 0, p, np.nan)
    np.testing.assert_allclose(wind.df.pred_lgbm.to_numpy(), pred, rtol=1e-12, equal_nan=True)


def test_nonpositive_predictions_are_nan(wind, solar):
    for tb in (wind, solar):
        for p in tb.predictors:
            x = tb.df[f"pred_{p}"]
            assert (x.dropna() > 0).all()
            share = tb.meta["prediction_nan"][p]
            assert x.isna().mean() == pytest.approx(share["share_rows_missing_in_source"]
                                                    + share["share_rows_set_nan_because_le_0"])


def test_loader_fast_from_cache():
    t0 = time.time()
    D.load("renewables", seed=0)
    D.load("renewables_solar", seed=0)
    assert time.time() - t0 < 60
