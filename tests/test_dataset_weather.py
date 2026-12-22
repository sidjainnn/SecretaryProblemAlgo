"""Dataset-specific checks for weather: batch counts and n, issue times of forecasts, climatology
from history only, and that values are changed only as documented (Kelvin shift + tie noise)."""
import numpy as np
import pandas as pd
import pytest

from secretary import datasets as D
from secretary.datasets import weather as W


@pytest.fixture(scope="module")
def tb():
    return D.load("weather", seed=0)


@pytest.fixture(scope="module")
def daily():
    return W.daily_table()[0]


def test_batch_counts_and_n(tb):
    g = tb.df.groupby("batch_id")
    assert (g.size() == W.N).all()
    starts = W.window_starts()
    n_windows = len(starts) * len(W.CITIES)
    dropped = sum(tb.meta["value_changes"]["dropped_windows"].values())
    assert g.ngroups == n_windows - dropped
    cut = W.split_cut(starts)
    n_hist = sum(s < cut for s in starts) * len(W.CITIES)
    split = g.split.first()
    assert (split == "history").sum() + (split == "test").sum() == g.ngroups
    if dropped == 0:
        assert (split == "history").sum() == n_hist


def test_windows_non_overlapping_and_t_chronological(tb):
    for city, c in tb.df.groupby("city"):
        dates = pd.to_datetime(c.date)
        assert dates.is_unique
    for _, g in tb.batches():
        assert np.allclose(g.t.to_numpy(), (np.arange(W.N) + 0.5) / W.N)
        d = pd.to_datetime(g.date).to_numpy()
        assert d[0] == np.datetime64(g.batch_start.iloc[0])
        assert (np.diff(d) == np.timedelta64(1, "D")).all()


def test_forecast_issue_times_precede_window(tb):
    leads = tb.meta["predictors"]["forecast_lead"]["leads_by_day"]
    s = pd.Timestamp("2025-01-01")
    for k in range(1, W.N + 1):
        L = W.lead_for_day(k, "forecast_lead")
        assert leads[k] == L
        if L > 0:
            assert W.latest_issue_time(s, k, L) < s
        else:
            assert k > W.MAX_LEAD
    # the cap-7 ladder is known at start for days 1..7 only, and the 1-day rung for day 1 only;
    # both are labelled as such in meta
    for k in range(1, W.N + 1):
        known = W.latest_issue_time(s, k, W.lead_for_day(k, "forecast_lead_cap7")) < s
        assert known == (k <= W.MAX_LEAD)
        assert (W.latest_issue_time(s, k, 1) < s) == (k == 1)
    assert "not available at window start" in tb.meta["predictors"]["forecast_lead_cap7"]["description"]
    assert ("Not available at window start; upper rung of the quality ladder only"
            in tb.meta["predictors"]["forecast_1day"]["description"])
    assert tb.meta["predictors"]["forecast_1day"]["kind"] == "external"


def test_forecast_columns_match_raw_leads(tb, daily):
    d = daily.set_index(["city", "date"])
    row = tb.df.iloc[: W.N * 3]
    for _, r in row.iterrows():
        rec = d.loc[(r.city, pd.Timestamp(r.date))]
        k = r.day
        exp = rec[f"fc_tmax_c_lead{k}"] if k <= W.MAX_LEAD else None
        if exp is not None:
            assert r.pred_forecast_lead == pytest.approx(exp + W.KELVIN)
        else:
            assert r.pred_forecast_lead == pytest.approx(r.pred_climatology)
        assert r.pred_forecast_lead_cap7 == pytest.approx(rec[f"fc_tmax_c_lead{min(k, 7)}"] + W.KELVIN)
        assert r.pred_forecast_1day == pytest.approx(rec["fc_tmax_c_lead1"] + W.KELVIN)


def test_persist_is_day_before_window(tb, daily):
    d = daily.set_index(["city", "date"]).tmax_c
    for b, g in list(tb.batches())[:50]:
        s = pd.Timestamp(g.batch_start.iloc[0])
        exp = d.loc[(g.city.iloc[0], s - pd.Timedelta(days=1))] + W.KELVIN
        assert np.allclose(g.pred_persist, exp)


def test_climatology_uses_history_only(tb, daily):
    first_test = pd.Timestamp(tb.meta["split"]["first_test_start"])
    assert first_test == pd.to_datetime(tb.df[tb.df.split == "test"].batch_start).min()
    assert tb.meta["predictors"]["climatology"]["train_end"] == first_test.date().isoformat()
    city = W.CITIES[0][0]
    c = daily[daily.city == city].set_index("date").sort_index()
    clim = W.climatology(c.index.to_series(), c.tmax_c, first_test)
    # changing every value on or after the first test window must not change climatology
    poisoned = c.tmax_c.where(c.index < first_test, 1e6)
    clim2 = W.climatology(c.index.to_series(), poisoned, first_test)
    pd.testing.assert_series_equal(clim, clim2)
    got = tb.df[tb.df.city == city]
    exp = clim.reindex(pd.to_datetime(got.date).dt.dayofyear).to_numpy() + W.KELVIN
    assert np.allclose(got.pred_climatology.to_numpy(), exp)


def test_values_changed_only_as_documented(tb, daily):
    d = daily.set_index(["city", "date"]).tmax_c
    raw = d.loc[list(zip(tb.df.city, pd.to_datetime(tb.df.date)))].to_numpy()
    assert np.allclose(tb.df.raw_value.to_numpy(), raw)
    assert np.allclose(tb.df.value_before_ties.to_numpy(), raw + W.KELVIN, atol=1e-9)
    diff = tb.df.value.to_numpy() - tb.df.value_before_ties.to_numpy()
    assert (diff >= 0).all() and (diff < 1e-6 * tb.df.value_before_ties.to_numpy()).all()
    vc = tb.meta["value_changes"]
    assert vc["kelvin_shift"] is True and 0 <= vc["share_batches_with_ties"] <= 1
    tied = tb.df.groupby("batch_id").value_before_ties.apply(lambda x: x.duplicated().any()).mean()
    assert vc["share_batches_with_ties"] == pytest.approx(tied)


def test_sunshine_config():
    sun = D.load("weather", seed=0, value="sunshine")
    D.validate(sun)
    assert (sun.df.value_before_ties > 0).all()
    assert (sun.df.groupby("batch_id").size() == W.N).all()
    assert sun.meta["value_unit"] == "h"
