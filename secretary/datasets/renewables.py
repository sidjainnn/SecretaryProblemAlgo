"""Belgian wind and solar output (Elia Open Data): sell one day's output at one quarter-hour.

Source: Elia Open Data (Belgian TSO), opendata.elia.be, Opendatasoft export API, no key.
  wind  = dataset ods031 "Wind power production estimation and forecast on Belgian grid (Historical)"
          5 segments per quarter-hour (offshore Federal/Elia, onshore Flanders and Wallonia, each
          Elia-connected and DSO-connected); we sum them to the Belgium total.
  solar = dataset ods032 "Photovoltaic power production estimation and forecast on Belgian grid
          (Historical)", region "Belgium" (already the national total).
Range: local (Europe/Brussels) days 2022-01-01 to 2024-12-31, one CSV export per dataset and year.

One batch = one local calendar day. Candidates: wind = the 96 quarter-hours; solar = daylight
quarter-hours only (measured > 0 and day-ahead forecast > 0), so n varies with the season.
Arrival time t = (local quarter index + 0.5) / 96 (chronological). Value = measured and upscaled
MW. Days whose local length is not 96 quarters (DST change days with 92 or 100, or missing data)
are dropped; wind days with any quarter-hour measured <= 0 (or missing) are dropped.

Predictors (weak to strong):
  persist    rule      measured at the same local quarter-hour yesterday
  weekahead  external  Elia week-ahead forecast
  dayahead   external  Elia day-ahead forecast published at 6 PM the day before
  lgbm       fitted    LightGBM on history: measured ~ dayahead, weekahead, persist, quarter, month
  intraday   external  Elia most-recent forecast; NOT available at decision time for later
                       quarters (updated during the day); top rung of the quality ladder only.
Predictions <= 0 become NaN. Split: history = 2022 and 2023, test = 2024.

Config: kind="wind" (default) or kind="solar". The solar variant is also registered as
"renewables_solar" so the shared interface tests check it.
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np
import pandas as pd

from . import DatasetTable, break_ties, fetch, raw_path, register

NAME = "renewables"
BASE = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets"
DATASET_ID = {"wind": "ods031", "solar": "ods032"}
YEARS = (2022, 2023, 2024)
TEST_YEAR = 2024
TZ = "Europe/Brussels"
Q = 96
FIELDS = ["measured", "mostrecentforecast", "dayaheadforecast", "dayahead11hforecast",
          "weekaheadforecast", "dayaheadconfidence10", "dayaheadconfidence90"]
LGBM_FEATURES = ["dayahead", "weekahead", "persist", "quarter", "month"]
LGBM_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                   subsample=1.0, colsample_bytree=1.0, deterministic=True, force_row_wise=True,
                   n_jobs=1, random_state=0, verbose=-1)
SLEEP_S = 3.0


# ----------------------------------------------------------------------------- download
def export_url(kind: str, year: int) -> str:
    """CSV export of one local (Brussels) calendar year. Brussels is UTC+1 on 1 January, so the
    local year is [Dec 31 23:00 UTC of year-1, Dec 31 23:00 UTC of year)."""
    from urllib.parse import urlencode
    sel = ["datetime"] + (["offshoreonshore", "region", "gridconnectiontype"] if kind == "wind" else []) + FIELDS
    where = f'datetime>="{year - 1}-12-31T23:00:00+00:00" and datetime<"{year}-12-31T23:00:00+00:00"'
    if kind == "solar":
        where += ' and region="Belgium"'
    q = {"select": ",".join(sel), "where": where, "timezone": "UTC", "order_by": "datetime",
         "delimiter": ";"}
    return f"{BASE}/{DATASET_ID[kind]}/exports/csv?{urlencode(q)}"


def sources(kind: str) -> list[dict]:
    """Fetch (or reuse) every yearly export, sequentially with a pause between real downloads."""
    out = []
    for y in YEARS:
        fn = f"{DATASET_ID[kind]}_{kind}_{y}.csv"
        cached = os.path.exists(raw_path(NAME, fn))
        out.append(fetch(export_url(kind, y), NAME, fn, timeout=600))
        if not cached:
            time.sleep(SLEEP_S)
    return out


# ----------------------------------------------------------------------------- parsing
def _read_quarters(kind: str, srcs: list[dict]) -> pd.DataFrame:
    """One row per UTC quarter-hour with Belgium totals (wind: sum of the 5 segments, NaN unless
    all 5 are present)."""
    from . import ROOT
    frames = [pd.read_csv(os.path.join(ROOT, s["file"]), sep=";", encoding="utf-8-sig") for s in srcs]
    raw = pd.concat(frames, ignore_index=True)
    raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
    if kind == "wind":
        g = raw.groupby("datetime")
        agg = g[FIELDS].sum(min_count=5)
        agg[g.size() != 5] = np.nan
        agg = agg.reset_index()
    else:
        agg = raw.drop_duplicates("datetime").drop(columns=["region"], errors="ignore")
    agg = agg.sort_values("datetime").reset_index(drop=True)
    return agg


def quarters(kind: str, srcs: list[dict]) -> pd.DataFrame:
    """Parsed quarter-hour table with local date and quarter index, cached as parquet (the cache
    name carries the source hashes, so new raw files invalidate it)."""
    key = hashlib.sha256("".join(s["sha256"] for s in srcs).encode()).hexdigest()[:12]
    path = raw_path(NAME, f"parsed_{kind}_{key}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    d = _read_quarters(kind, srcs)
    local = d["datetime"].dt.tz_convert(TZ)
    d["date"] = local.dt.strftime("%Y-%m-%d")
    d["quarter"] = d.groupby("date").cumcount()
    d["quarters_in_day"] = d.groupby("date")["datetime"].transform("size")
    d = d.rename(columns={"measured": "measured", "mostrecentforecast": "intraday",
                          "dayaheadforecast": "dayahead", "dayahead11hforecast": "dayahead11h",
                          "weekaheadforecast": "weekahead", "dayaheadconfidence10": "q10_dayahead",
                          "dayaheadconfidence90": "q90_dayahead"})
    d.to_parquet(path, index=False)
    return d


# ----------------------------------------------------------------------------- building the table
def add_persist(d: pd.DataFrame) -> pd.DataFrame:
    """persist = measured at the same local quarter index on the previous calendar day; NaN when
    yesterday is missing or is not a 96-quarter day."""
    full = d[d.quarters_in_day == Q][["date", "quarter", "measured"]].copy()
    full["date"] = (pd.to_datetime(full.date) + pd.Timedelta("1D")).dt.strftime("%Y-%m-%d")
    full = full.rename(columns={"measured": "persist"})
    return d.merge(full, on=["date", "quarter"], how="left")


def candidates(d: pd.DataFrame, kind: str) -> tuple[pd.DataFrame, dict]:
    """Apply the day and candidate filters; return candidate rows and drop statistics."""
    days = d.groupby("date").agg(nq=("quarters_in_day", "first"))
    stats = {"days_total": int(len(days)),
             "days_dropped_dst": int(days.nq.isin([92, 100]).sum()),
             "days_dropped_incomplete": int((~days.nq.isin([92, 96, 100])).sum())}
    d = d[d.quarters_in_day == Q]
    if kind == "wind":
        bad = d.groupby("date").measured.apply(lambda x: bool((x.isna() | (x <= 0)).any()))
        stats["days_dropped_nonpositive_or_missing"] = int(bad.sum())
        stats["share_96q_days_dropped_nonpositive_or_missing"] = float(bad.mean())
        c = d[~d.date.isin(bad[bad].index)].copy()
    else:
        day = (d.measured > 0) & (d.dayahead > 0)
        stats["share_96q_rows_daylight"] = float(day.mean())
        c = d[day].copy()
        few = c.groupby("date").size()
        few = few[few < 2].index
        stats["days_dropped_lt2_daylight"] = int(len(few)) + int(d.date.nunique() - c.date.nunique())
        c = c[~c.date.isin(few)]
    c["month"] = pd.to_datetime(c.date).dt.month
    return c.reset_index(drop=True), stats


def fit_lgbm(history: pd.DataFrame):
    """LightGBM regressor of measured on LGBM_FEATURES, fitted on history candidate rows only."""
    import lightgbm as lgb
    m = lgb.LGBMRegressor(**LGBM_PARAMS)
    m.fit(history[LGBM_FEATURES].astype(float), history.measured.astype(float))
    return m


def _positive(x) -> np.ndarray:
    x = np.asarray(x, float).copy()
    x[~(x > 0)] = np.nan
    return x


def build(kind: str = "wind", seed: int = 0) -> DatasetTable:
    if kind not in DATASET_ID:
        raise ValueError(f"kind must be 'wind' or 'solar', got {kind!r}")
    srcs = sources(kind)
    d = add_persist(quarters(kind, srcs))
    c, stats = candidates(d, kind)
    c["split"] = np.where(pd.to_datetime(c.date).dt.year >= TEST_YEAR, "test", "history")
    first_test = c.loc[c.split == "test", "date"].min()
    hist = c[c.split == "history"]
    model = fit_lgbm(hist)
    c["lgbm"] = model.predict(c[LGBM_FEATURES].astype(float))

    # ties: jitter only the batches that have tied measured values, with a seeded rng
    rng = np.random.default_rng(seed)
    value = c.measured.to_numpy(float).copy()
    tied_batches = 0
    for date, idx in c.groupby("date", sort=True).indices.items():
        v = value[idx]
        if len(np.unique(v)) < len(v):
            value[idx] = break_ties(v, rng)
            tied_batches += 1
    n_batches = c.date.nunique()

    df = pd.DataFrame({
        "batch_id": kind + "-" + c.date,
        "batch_start": c.date.values,
        "t": (c.quarter.to_numpy(float) + 0.5) / Q,
        "value": value,
        "split": c.split.values,
        "pred_persist": _positive(c.persist),
        "pred_weekahead": _positive(c.weekahead),
        "pred_dayahead": _positive(c.dayahead),
        "pred_lgbm": _positive(c.lgbm),
        "pred_intraday": _positive(c.intraday),
        "q10_dayahead": c.q10_dayahead.values,
        "q90_dayahead": c.q90_dayahead.values,
        "measured_mw": c.measured.values,
        "dayahead11h_mw": c.dayahead11h.values,
        "quarter": c.quarter.values,
        "datetime_utc": c.datetime.dt.strftime("%Y-%m-%dT%H:%M:%SZ").values,
    })
    raw_pred = {"persist": c.persist, "weekahead": c.weekahead, "dayahead": c.dayahead,
                "lgbm": c.lgbm, "intraday": c.intraday}
    pred_nan = {p: {"share_rows_missing_in_source": float(s.isna().mean()),
                    "share_rows_set_nan_because_le_0": float((s <= 0).mean())} for p, s in raw_pred.items()}
    train_end = (pd.Timestamp(hist.date.max()) + pd.Timedelta("1D")).strftime("%Y-%m-%d")
    assert train_end <= first_test
    sizes = df.groupby("batch_id").size()
    name = NAME if kind == "wind" else f"{NAME}_solar"
    value_def = ("Belgium total wind output: sum of Elia's 5 segments (offshore, onshore Flanders and "
                 "Wallonia, Elia- and DSO-connected), measured and upscaled, MW, quarter-hour average"
                 if kind == "wind" else
                 "Belgium total photovoltaic output (region 'Belgium'), measured and upscaled, MW, quarter-hour average")
    candidates_def = ("all 96 local quarter-hours of the day" if kind == "wind" else
                      "daylight quarter-hours only: measured > 0 and day-ahead (6 PM) forecast > 0")
    meta = {
        "name": name,
        "kind": kind,
        "description": (f"Elia Belgium {kind} output; one batch = one local day (Europe/Brussels); "
                        f"candidates = {candidates_def}; decision = the one quarter-hour at which to sell."),
        "value_definition": value_def + "; ties (if any) broken with break_ties (relative noise < 1e-6)",
        "order": "chronological",
        "sources": srcs,
        "predictors": {
            "persist": {"description": "measured at the same local quarter-hour yesterday (NaN if yesterday is not a 96-quarter day)",
                        "kind": "rule", "trained_on": "none", "train_end": None,
                        "known_at_decision": True},
            "weekahead": {"description": "Elia week-ahead forecast (weekaheadforecast); the portal gives no issue time, its horizon is longer than the day-ahead",
                          "kind": "external", "known_at_decision": True},
            "dayahead": {"description": "Elia day-ahead forecast published at 6 PM (Brussels) the day before (dayaheadforecast, labelled 'Day-ahead 6PM forecast')",
                         "kind": "external", "known_at_decision": True},
            "lgbm": {"description": "LightGBM on history candidate rows: measured ~ dayahead, weekahead, persist, quarter, month",
                     "kind": "fitted", "trained_on": "history", "train_end": train_end,
                     "params": {k: v for k, v in LGBM_PARAMS.items()}, "known_at_decision": True},
            "intraday": {"description": ("Elia most-recent forecast (mostrecentforecast). Top rung of the quality ladder only: "
                                         "not available at decision time for later quarters (it is updated during the day)."),
                         "kind": "external", "known_at_decision": False},
        },
        "split_rule": f"history = local days before {TEST_YEAR}-01-01, test = {TEST_YEAR}",
        "batch_stats": {**stats, "batches": int(n_batches),
                        "history_batches": int(hist.date.nunique()),
                        "test_batches": int(n_batches - hist.date.nunique()),
                        "n_min_median_max": [int(sizes.min()), float(sizes.median()), int(sizes.max())]},
        "value_changes": {"tied_batches": int(tied_batches),
                          "share_batches_with_ties": float(tied_batches / n_batches),
                          "how": "break_ties(values, default_rng(seed)) on the whole batch, only for batches with tied measured values; measured_mw keeps the raw value"},
        "prediction_nan": pred_nan,
        "issue_times": ("No issue timestamps in the data. Elia definitions: day-ahead 6 PM forecast is published at 18:00 the day "
                        "before (dayahead11h at 11:00, kept as metadata column dayahead11h_mw); week-ahead is published days ahead; "
                        "most-recent is the latest intraday update, so it is not known at day start."),
        "seed": seed,
        "notes": ("Elia notes deltas (mostly 100 to 300 MW per quarter-hour, about 10% of the time, 2018 to 2023) between "
                  "offshore measured and upscaled and validated metering." if kind == "wind" else
                  "n varies by season (daylight length)."),
    }
    return DatasetTable(df.reset_index(drop=True), meta)


@register("renewables")
def load(seed: int = 0, kind: str = "wind", **config) -> DatasetTable:
    return build(kind=kind, seed=seed)


@register("renewables_solar")
def load_solar(seed: int = 0, **config) -> DatasetTable:
    return build(kind="solar", seed=seed)
