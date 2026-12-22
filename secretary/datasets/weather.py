"""Weather (Open-Meteo): pick the best day in a 14-day window to hold an outdoor event, n = 14.

Sources (free, no key, non-commercial terms):
  * observed values: Historical Weather API (archive-api.open-meteo.com, ERA5 based), daily
    temperature_2m_max and sunshine_duration, in local days (timezone=auto; Open-Meteo applies one fixed
    UTC offset per response, so days do not shift with daylight saving; both APIs use the same).
  * archived forecasts: Previous Runs API (previous-runs-api.open-meteo.com, default best_match
    model), hourly temperature_2m_previous_dayK and sunshine_duration_previous_dayK, K = 1..7.
    Per the API docs, `_previous_dayK` at valid hour T is the forecast from the run issued
    K x 24 hours before T. Most models are archived from January 2024 only, so windows start on
    2024-03-01.
One raw JSON per city per API (20 requests in total, sequential with a pause), cached under
data/raw/weather/; the parsed daily table is cached as parquet.

One batch = one city and one non-overlapping 14-day window. Candidates are the 14 days in
calendar order, t = (day index + 0.5) / 14 (chronological). Default value: observed daily max
temperature in KELVIN (deg C + 273.15) so that every value is > 0. config value="sunshine":
observed daily sunshine duration in hours; windows with any zero-sunshine day are dropped.

Predictors (window starts at local midnight of day 1 = S; day k is S + k - 1, k = 1..14):
  climatology    rule      smoothed day-of-year mean (+-15 days, circular) of the observed value
                           over dates strictly before the first test window, per city.
  persist        rule      observed value on day S - 1, the same for all 14 days.
  forecast_lead  external  day k <= 7: the lead-k forecast (`_previous_dayk`); every hour of day k
                           is then forecast >= 24k hours ahead, so the run is issued no later than
                           S - 1, 23:00 local. Days 8..14: no forecast issued before S is archived
                           (the archive stops at lead 7), so these days get the climatology value.
                           Fully known at window start.
  forecast_lead_cap7 external  the literal "lead min(k, 7)" ladder: day k uses `_previous_day{min(k,7)}`.
                           Days 8..14 are issued inside the window (day k uses a run from day k - 7),
                           so NOT available at window start for days 8..14.
  forecast_1day  external  the 1-day-ahead forecast for every day. Not available at window start;
                           upper rung of the quality ladder only.
Daily forecast values: max (temperature) or sum (sunshine) of the 24 hourly forecast values of the
local day; NaN if fewer than 23 of the 24 hours are present. No ensemble predictor: Open-Meteo
offers no free archive of past ensemble runs.

Split: windows (the same dates for every city) starting before 60% of the time span are history,
the rest test. Ties (values are rounded to 0.1 deg C or 0.01 s) are broken with break_ties and a
seeded rng; the share of batches that had ties is in meta['value_changes'].
"""
from __future__ import annotations

import json
import os
import time
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from . import DatasetTable, break_ties, fetch, raw_path, register

N = 14
MAX_LEAD = 7
FIRST_START = "2024-03-01"
DATA_START = "2024-01-01"
DATA_END = "2026-12-13"
HISTORY_SHARE = 0.6
CLIM_HALF_WIDTH = 15
SUN_FLOOR_H = 0.1
KELVIN = 273.15
PAUSE_S = 15

# (name, latitude, longitude), roughly from stable to volatile climates
CITIES = [
    ("singapore", 1.29, 103.85),
    ("dubai", 25.20, 55.27),
    ("phoenix", 33.45, -112.07),
    ("los_angeles", 34.05, -118.24),
    ("madrid", 40.42, -3.70),
    ("chicago", 41.88, -87.63),
    ("london", 51.51, -0.13),
    ("dublin", 53.35, -6.26),
    ("reykjavik", 64.15, -21.94),
    ("wellington", -41.29, 174.78),
]

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS = "https://previous-runs-api.open-meteo.com/v1/forecast"
FC_VARS = [f"{v}_previous_day{k}" for v in ("temperature_2m", "sunshine_duration") for k in range(1, MAX_LEAD + 1)]
PARSED_VERSION = 1


def _urls(lat, lon):
    base = {"latitude": lat, "longitude": lon, "start_date": DATA_START, "end_date": DATA_END, "timezone": "auto"}
    a = ARCHIVE + "?" + urlencode({**base, "daily": "temperature_2m_max,sunshine_duration"})
    p = PREVIOUS + "?" + urlencode({**base, "hourly": ",".join(FC_VARS)})
    return a, p


def download() -> list[dict]:
    """Fetch (or reuse) every raw file; sequential, with a pause before each real download."""
    sources = []
    for name, lat, lon in CITIES:
        for url, fname in zip(_urls(lat, lon), (f"archive_{name}.json", f"previous_runs_{name}.json")):
            if not os.path.exists(raw_path("weather", fname)):
                time.sleep(PAUSE_S)
            sources.append(fetch(url, "weather", fname, timeout=600))
    return sources


def _parse_city(name: str) -> pd.DataFrame:
    a = json.load(open(raw_path("weather", f"archive_{name}.json")))
    p = json.load(open(raw_path("weather", f"previous_runs_{name}.json")))
    if "daily" not in a or "hourly" not in p:
        raise ValueError(f"weather: bad raw file for {name}")
    if a.get("utc_offset_seconds") != p.get("utc_offset_seconds"):
        raise ValueError(f"weather: archive and previous-runs local days differ for {name}")
    d = pd.DataFrame({"date": pd.to_datetime(a["daily"]["time"]),
                      "tmax_c": pd.Series(a["daily"]["temperature_2m_max"], dtype=float),
                      "sunshine_h": pd.Series(a["daily"]["sunshine_duration"], dtype=float) / 3600.0})
    h = pd.DataFrame({k: pd.Series(v, dtype=float) if k != "time" else pd.to_datetime(v)
                      for k, v in p["hourly"].items()})
    h["date"] = h.time.dt.floor("D")
    agg = {}
    for k in range(1, MAX_LEAD + 1):
        tc, sc = f"temperature_2m_previous_day{k}", f"sunshine_duration_previous_day{k}"
        g = h.groupby("date")
        full = g[tc].count() >= 23
        agg[f"fc_tmax_c_lead{k}"] = g[tc].max().where(full)
        fulls = g[sc].count() >= 23
        agg[f"fc_sun_h_lead{k}"] = (g[sc].sum() / 3600.0).where(fulls)
    f = pd.DataFrame(agg).reset_index()
    out = d.merge(f, on="date", how="left")
    out.insert(0, "city", name)
    out["utc_offset_s"] = p.get("utc_offset_seconds")
    return out


def daily_table() -> tuple[pd.DataFrame, list[dict]]:
    """Parsed daily table for every city (observed + forecast leads), cached as parquet."""
    sources = download()
    cache = raw_path("weather", f"parsed_daily_v{PARSED_VERSION}.parquet")
    key = raw_path("weather", f"parsed_daily_v{PARSED_VERSION}.json")
    shas = [s["sha256"] for s in sources]
    if os.path.exists(cache) and os.path.exists(key) and json.load(open(key)) == shas:
        return pd.read_parquet(cache), sources
    df = pd.concat([_parse_city(c[0]) for c in CITIES], ignore_index=True)
    df.to_parquet(cache, index=False)
    json.dump(shas, open(key, "w"))
    return df, sources


def window_starts(end: str = DATA_END) -> list[pd.Timestamp]:
    s, e = pd.Timestamp(FIRST_START), pd.Timestamp(end)
    out = []
    while s + pd.Timedelta(days=N - 1) <= e:
        out.append(s)
        s += pd.Timedelta(days=N)
    return out


def split_cut(starts) -> pd.Timestamp:
    """Windows starting strictly before this date are history."""
    s0, s1 = min(starts), max(starts)
    return s0 + (s1 - s0) * HISTORY_SHARE


def climatology(dates: pd.Series, values: pd.Series, before: pd.Timestamp,
                half_width: int = CLIM_HALF_WIDTH) -> pd.Series:
    """Smoothed day-of-year mean of values over dates strictly before `before`; returns a Series
    indexed by day of year 1..366."""
    m = (dates < before) & values.notna()
    doy = dates[m].dt.dayofyear.to_numpy()
    v = values[m].to_numpy()
    out = {}
    for d in range(1, 367):
        dist = np.abs(doy - d)
        dist = np.minimum(dist, 366 - dist)
        sel = dist <= half_width
        out[d] = v[sel].mean() if sel.any() else np.nan
    return pd.Series(out)


def lead_for_day(k: int, predictor: str) -> int:
    """Forecast lead (days) used for day k (1-based) of the window; 0 = climatology fill."""
    if predictor == "forecast_lead":
        return k if k <= MAX_LEAD else 0
    if predictor == "forecast_lead_cap7":
        return min(k, MAX_LEAD)
    if predictor == "forecast_1day":
        return 1
    raise ValueError(predictor)


def latest_issue_time(window_start: pd.Timestamp, k: int, lead: int) -> pd.Timestamp:
    """Latest possible issue time (local) of the forecast for day k at the given lead: the last
    hour of day k (23:00) minus lead x 24 hours."""
    return window_start + pd.Timedelta(days=k - 1, hours=23) - pd.Timedelta(hours=24 * lead)


@register("weather")
def load(seed: int = 0, value: str = "tmax", **config) -> DatasetTable:
    if value not in ("tmax", "sunshine"):
        raise ValueError("value must be 'tmax' or 'sunshine'")
    daily, sources = daily_table()
    obs_col, fc_prefix = ("tmax_c", "fc_tmax_c_lead") if value == "tmax" else ("sunshine_h", "fc_sun_h_lead")
    starts = window_starts()
    cut = split_cut(starts)
    first_test = min(s for s in starts if s >= cut)
    shift = KELVIN if value == "tmax" else 0.0

    rows, dropped, floored, n_pred_total = [], {"missing_value": 0, "zero_sunshine": 0}, {}, 0
    for city, _, _ in CITIES:
        c = daily[daily.city == city].set_index("date").sort_index()
        clim = climatology(c.index.to_series(), c[obs_col], first_test)
        for s in starts:
            days = pd.date_range(s, periods=N, freq="D")
            obs = c[obs_col].reindex(days)
            if obs.isna().any():
                dropped["missing_value"] += 1
                continue
            if value == "sunshine" and (obs <= 0).any():
                dropped["zero_sunshine"] += 1
                continue
            prev = c[obs_col].get(s - pd.Timedelta(days=1), np.nan)
            clim_k = clim.reindex(days.dayofyear).to_numpy()
            fc = {L: c[f"{fc_prefix}{L}"].reindex(days).to_numpy() for L in range(1, MAX_LEAD + 1)}
            preds = {"climatology": clim_k, "persist": np.full(N, prev, float)}
            for p in ("forecast_lead", "forecast_lead_cap7", "forecast_1day"):
                x = np.empty(N)
                for k in range(1, N + 1):
                    L = lead_for_day(k, p)
                    x[k - 1] = clim_k[k - 1] if L == 0 else fc[L][k - 1]
                preds[p] = x
            split = "history" if s < cut else "test"
            for k in range(N):
                r = {"batch_id": f"{city}_{s.date().isoformat()}", "batch_start": s.date().isoformat(),
                     "t": (k + 0.5) / N, "value": obs.iloc[k] + shift, "split": split,
                     "city": city, "date": days[k].date().isoformat(), "day": k + 1,
                     "raw_value": obs.iloc[k]}
                for p, x in preds.items():
                    r[f"pred_{p}"] = x[k] + shift
                rows.append(r)
    df = pd.DataFrame(rows)
    pcols = [c for c in df.columns if c.startswith("pred_")]
    if value == "sunshine":
        for c in pcols:
            low = df[c] < SUN_FLOOR_H
            floored[c[5:]] = float(low.mean())
            df.loc[low, c] = SUN_FLOOR_H

    # ties: record, then break with a seeded rng (values only; predictions are not required distinct)
    tied = df.groupby("batch_id", sort=False).value.apply(lambda x: x.duplicated().any())
    tied_max = df.groupby("batch_id", sort=False).value.apply(lambda x: (x == x.max()).sum() > 1)
    df["value_before_ties"] = df.value
    df["value"] = break_ties(df.value.to_numpy(), np.random.default_rng(seed))

    first_test_s = first_test.date().isoformat()
    unit = "K" if value == "tmax" else "h"
    vdef = ("observed (ERA5 archive) daily max 2 m temperature in KELVIN (deg C + 273.15), plus "
            "tie-breaking noise below 1e-6 x value; ratios are therefore in Kelvin, which compresses them "
            "toward 1" if value == "tmax" else
            "observed (ERA5 archive) daily sunshine duration in hours; windows with any zero day dropped; "
            "plus tie-breaking noise below 1e-6 x max(value, 1)")
    clim_info = {"kind": "rule", "trained_on": "history", "train_end": first_test_s}
    meta = {
        "name": "weather",
        "description": ("Open-Meteo, 10 cities, non-overlapping 14-day windows from 2024-03-01; pick the best "
                        "day for an outdoor event (n = 14)."),
        "value_definition": vdef,
        "value_unit": unit,
        "order": "chronological",
        "sources": sources,
        "predictors": {
            "climatology": {"description": (f"smoothed day-of-year mean (+-{CLIM_HALF_WIDTH} days, circular) of the "
                                            f"observed value over dates before the first test window "
                                            f"({first_test_s}), per city"), **clim_info},
            "persist": {"description": "observed value on the day before the window starts, for all 14 days",
                        "kind": "rule", "trained_on": "none", "train_end": None},
            "forecast_lead": {"description": ("archived best_match forecast; day k <= 7 uses lead k "
                                              "(_previous_dayk, issued <= 23:00 local on the day before the "
                                              "window); days 8..14 have no archived forecast issued before the "
                                              "window and use the climatology value. Known at window start."),
                              "kind": "external", "leads_by_day": {k: lead_for_day(k, "forecast_lead") for k in range(1, N + 1)},
                              "lead_0_means": "climatology fill"},
            "forecast_lead_cap7": {"description": ("archived forecast with lead min(k, 7) for day k. Days 1..7 known "
                                                   "at window start; days 8..14 are issued inside the window (run of "
                                                   "day k - 7), so not available at window start for those days."),
                                   "kind": "external",
                                   "leads_by_day": {k: lead_for_day(k, "forecast_lead_cap7") for k in range(1, N + 1)}},
            "forecast_1day": {"description": ("1-day-ahead archived forecast for every day. Not available at window "
                                              "start; upper rung of the quality ladder only."),
                              "kind": "external", "leads_by_day": {k: 1 for k in range(1, N + 1)}},
        },
        "split": {"rule": f"windows starting before {cut.date().isoformat()} (first {int(HISTORY_SHARE*100)}% of the "
                          f"span of window starts) are history", "first_test_start": first_test_s},
        "cities": [{"name": n, "latitude": la, "longitude": lo} for n, la, lo in CITIES],
        "value_changes": {
            "kelvin_shift": value == "tmax",
            "tie_breaking": "break_ties(scale=1e-6, rng=default_rng(seed)) on every value",
            "share_batches_with_ties": float(tied.mean()),
            "share_batches_with_tied_max": float(tied_max.mean()),
            "dropped_windows": dropped,
            "prediction_floor_h": SUN_FLOOR_H if value == "sunshine" else None,
            "share_rows_prediction_floored": floored or None,
        },
        "config": {"value": value},
        "seed": seed,
        "notes": ("Forecasts are the best_match model at the city grid point; observations are ERA5 at a nearby "
                  "grid point, so forecasts carry a model/grid bias. No ensemble predictor (no free ensemble archive). "
                  "Climatology uses only about 1.8 years of history (2024-01-01 to the first test window), smoothed by day of year."),
    }
    return DatasetTable(df, meta)
