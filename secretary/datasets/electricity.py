"""NYISO zonal electricity prices: sell 1 MWh once per day at the best real-time hour.

Source: NYISO public archives, monthly zip files of daily CSVs (mis.nyiso.com/public/csv/):
  rtlbmp   hourly integrated real-time zonal LBMP ("Integrated Real-Time Actual LBMP - Zonal")
  damlbmp  hourly day-ahead zonal LBMP
for 2020-12 (feature warm-up only) through 2024-12, zones N.Y.C., WEST, CAPITL, LONGIL.

One batch = one zone-day; candidates are its 24 clock hours (n = 24), value = the real-time LBMP
of that hour in $/MWh, t = (hour + 0.5) / 24 (real order). History: 2021-01-01..2022-12-31,
test: 2023-01-01..2024-12-31. Days with 23 or 25 hours (DST changes) are dropped.

Positivity. Default (floor=None): keep only zone-days whose 24 real-time prices are all > 0;
predictions <= 0 become NaN. With floor=f (for example floor=1.0): keep every 24-hour zone-day,
values and predictions are floored at f ($/MWh).
Ties: batches with repeated values get secretary.datasets.break_ties noise (seeded rng).

Predictors (all known before 00:00 of the decision day):
  persist   real-time price at the same hour yesterday (rule)
  seasonal  mean real-time price at the same hour over the previous 28 days (rule)
  dayahead  NYISO day-ahead LBMP for that zone-hour, published the day before (external)
  lgbm      LightGBM on dayahead, persist, seasonal, hour, weekday, month, zone; fitted on history
            zone-hours only (fitted)
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd

from . import ROOT, DatasetTable, break_ties, fetch, raw_path, register

NAME = "electricity"
BASE = "http://mis.nyiso.com/public/csv"
ZONES = {"N.Y.C.": "NYC", "WEST": "WEST", "CAPITL": "CAPITL", "LONGIL": "LONGIL"}
FIRST_MONTH, LAST_MONTH = "2020-12", "2024-12"   # 2020-12 is warm-up for persist/seasonal only
HISTORY = ("2021-01-01", "2022-12-31")
TEST = ("2023-01-01", "2024-12-31")
SEASONAL_DAYS = 28
DAM_POSTED_HOUR = 11      # NYISO posts DAM results by about 11:00 Eastern on the day before
LGBM_PARAMS = dict(objective="regression", n_estimators=400, learning_rate=0.03, num_leaves=31,
                   min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                   random_state=0, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
LGBM_FEATURES = ["dayahead", "persist", "seasonal", "hour", "weekday", "month", "zone_code"]
PARSED = "nyiso_hourly_v1.parquet"
PARSED_SOURCES = "nyiso_hourly_v1_sources.json"


def _months():
    return [p.strftime("%Y%m01") for p in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M")]


def _download_all() -> list[dict]:
    """Fetch every monthly zip (sequential, 1 s pause after each real download)."""
    sources = []
    for kind in ("rtlbmp", "damlbmp"):
        for m in _months():
            fn = f"{m}{kind}_zone_csv.zip"
            cached = os.path.exists(raw_path(NAME, fn))
            sources.append(fetch(f"{BASE}/{kind}/{fn}", NAME, fn))
            if not cached:
                time.sleep(1.0)
    return sources


def _parse_zip(path: str) -> pd.DataFrame:
    out = []
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            d = pd.read_csv(io.BytesIO(z.read(member)))
            d = d[d["Name"].isin(list(ZONES))]
            out.append(pd.DataFrame({"stamp": d["Time Stamp"].values, "zone": d["Name"].map(ZONES).values,
                                     "lbmp": d["LBMP ($/MWHr)"].astype(float).values}))
    return pd.concat(out, ignore_index=True)


def raw_hourly() -> tuple[pd.DataFrame, list[dict]]:
    """Long frame (kind, zone, date, hour, lbmp) of every row in the archives for the four zones,
    with DST days kept as published (23 or 25 rows), plus the source records. Cached as parquet."""
    pq, sj = raw_path(NAME, PARSED), raw_path(NAME, PARSED_SOURCES)
    if os.path.exists(pq) and os.path.exists(sj):
        sources = json.load(open(sj))
        if all(os.path.exists(os.path.join(ROOT, s["file"])) for s in sources):
            return pd.read_parquet(pq), sources
    sources = _download_all()
    frames = []
    for s in sources:
        kind = "rt" if "/rtlbmp/" in s["url"] else "da"
        d = _parse_zip(raw_path(NAME, os.path.basename(s["file"])))
        d.insert(0, "kind", kind)
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(raw.pop("stamp"), format="%m/%d/%Y %H:%M")
    raw["date"] = ts.dt.normalize()
    raw["hour"] = ts.dt.hour.astype(int)
    raw.to_parquet(pq, index=False)
    with open(sj, "w") as f:
        json.dump(sources, f, indent=1)
    return raw, sources


def _wide(raw: pd.DataFrame, kind: str) -> tuple[pd.DataFrame, pd.Series]:
    """(zone, date) x hour 0..23 table (mean over the repeated fall-back hour) and the number of
    published rows per (zone, date)."""
    d = raw[raw.kind == kind]
    counts = d.groupby(["zone", "date"]).size()
    w = d.groupby(["zone", "date", "hour"]).lbmp.mean().unstack("hour").reindex(columns=range(24))
    return w, counts


def _features(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (zone, date, hour) with rt, dayahead, persist, seasonal, n_rt_rows, n_da_rows."""
    rt, nrt = _wide(raw, "rt")
    da, nda = _wide(raw, "da")
    parts = []
    days = pd.date_range(raw.date.min(), raw.date.max(), freq="D")
    for z in ZONES.values():
        r = rt.loc[z].reindex(days)                       # calendar-complete, missing days NaN
        persist = r.shift(1)
        seasonal = r.shift(1).rolling(SEASONAL_DAYS, min_periods=SEASONAL_DAYS - 4).mean()
        a = da.loc[z].reindex(days)
        f = pd.DataFrame({
            "rt": r.stack(future_stack=True), "dayahead": a.stack(future_stack=True),
            "persist": persist.stack(future_stack=True), "seasonal": seasonal.stack(future_stack=True)})
        f.index.names = ["date", "hour"]
        f = f.reset_index()
        f.insert(0, "zone", z)
        f["n_rt_rows"] = nrt.loc[z].reindex(days).fillna(0).astype(int).repeat(24).values
        f["n_da_rows"] = nda.loc[z].reindex(days).fillna(0).astype(int).repeat(24).values
        parts.append(f)
    f = pd.concat(parts, ignore_index=True)
    f["weekday"] = f.date.dt.weekday
    f["month"] = f.date.dt.month
    f["zone_code"] = f.zone.map({z: i for i, z in enumerate(ZONES.values())})
    return f


def fit_lgbm(feat: pd.DataFrame):
    """LightGBM fitted on history zone-hours only (24-hour days, raw real-time price as target)."""
    import lightgbm as lgb
    h = feat[(feat.date >= HISTORY[0]) & (feat.date <= HISTORY[1]) & (feat.n_rt_rows == 24)
             & feat.rt.notna()]
    m = lgb.LGBMRegressor(**LGBM_PARAMS)
    m.fit(h[LGBM_FEATURES], h.rt, categorical_feature=["zone_code"])
    return m, h


def _positive(x: np.ndarray, floor: float | None) -> np.ndarray:
    x = np.asarray(x, float)
    if floor is None:
        return np.where(x > 0, x, np.nan)
    return np.where(np.isnan(x), np.nan, np.maximum(x, floor))


@register(NAME)
def load(seed: int = 0, floor: float | None = None, **config) -> DatasetTable:
    raw, sources = raw_hourly()
    feat = _features(raw)
    model, hist_rows = fit_lgbm(feat)
    feat["lgbm"] = model.predict(feat[LGBM_FEATURES])

    period = (feat.date >= HISTORY[0]) & (feat.date <= TEST[1])
    f = feat[period].copy()
    zd = f.groupby(["zone", "date"]).agg(n_rt=("n_rt_rows", "first"), rt_ok=("rt", lambda x: x.notna().all()),
                                         rt_pos=("rt", lambda x: (x > 0).all()))
    total_zd = len(zd)
    dst = zd.n_rt != 24
    incomplete = (~dst) & (~zd.rt_ok)
    keep = (~dst) & zd.rt_ok
    nonpos = keep & ~zd.rt_pos
    if floor is None:
        keep &= zd.rt_pos
    kept = zd[keep].index
    f = f.set_index(["zone", "date"]).loc[kept].reset_index().sort_values(["date", "zone", "hour"])
    f = f.reset_index(drop=True)

    value = f.rt.to_numpy(float)
    floored = np.zeros(len(f), bool)
    if floor is not None:
        floored = value < floor
        value = np.maximum(value, floor)
    f["batch_id"] = f.zone + "-" + f.date.dt.strftime("%Y-%m-%d")
    tied = pd.Series(value).groupby(f.batch_id.values).transform(lambda x: x.duplicated(keep=False).any())
    tied = tied.to_numpy(bool)
    rng = np.random.default_rng(seed)
    jitter = break_ties(value, rng)
    value = np.where(tied, jitter, value)

    day = f.date
    hour_end_yday = day - pd.Timedelta(days=1) + pd.to_timedelta(f.hour + 1, unit="h")
    dam_issue = day - pd.Timedelta(days=1) + pd.Timedelta(hours=DAM_POSTED_HOUR)
    df = pd.DataFrame({
        "batch_id": f.batch_id.values,
        "batch_start": day.dt.strftime("%Y-%m-%d").values,
        "t": ((f.hour + 0.5) / 24).values,
        "value": value,
        "split": np.where(day <= pd.Timestamp(HISTORY[1]), "history", "test"),
        "pred_persist": _positive(f.persist, floor),
        "pred_seasonal": _positive(f.seasonal, floor),
        "pred_dayahead": _positive(f.dayahead, floor),
        "pred_lgbm": _positive(f.lgbm, floor),
        "zone": f.zone.values, "hour": f.hour.values,
        "value_raw": f.rt.values, "dayahead_raw": f.dayahead.values,
        "floored": floored, "tie_jitter": tied,
        "issued_persist": hour_end_yday.values,
        "issued_seasonal": hour_end_yday.values,
        "issued_dayahead": dam_issue.values,
        "issued_lgbm": np.maximum(hour_end_yday.values, dam_issue.values),
    })
    batches = df.groupby("batch_id").agg(tie=("tie_jitter", "first"), split=("split", "first"))
    train_end = hist_rows.date.max().strftime("%Y-%m-%d")
    issue_note = "issued_<name> column; always <= 00:00 of the decision day (batch_start)"
    meta = {
        "name": NAME,
        "description": "NYISO zonal real-time electricity prices, one zone-day = sell 1 MWh at one of 24 hours.",
        "value_definition": ("integrated hourly real-time zonal LBMP in $/MWh (NYISO rtlbmp)"
                             + (", zone-days with any price <= 0 dropped" if floor is None
                                else f", floored at {floor} $/MWh")
                             + ", plus break_ties noise (<= 1e-6 relative) in tied batches"),
        "order": "chronological",
        "sources": sources,
        "predictors": {
            "persist": {"description": "real-time LBMP of the same zone and hour on the previous day",
                        "kind": "rule", "issued": "end of that hour on the previous day; " + issue_note},
            "seasonal": {"description": f"mean real-time LBMP at the same zone and hour over the previous "
                                        f"{SEASONAL_DAYS} days (at least {SEASONAL_DAYS - 4} present)",
                         "kind": "rule", "issued": "end of that hour on the previous day; " + issue_note},
            "dayahead": {"description": "official NYISO day-ahead zonal LBMP for that hour (damlbmp)",
                         "kind": "external",
                         "issued": f"DAM results posted by about {DAM_POSTED_HOUR}:00 Eastern on the previous day; "
                                   + issue_note},
            "lgbm": {"description": "LightGBM regression of real-time LBMP on " + ", ".join(LGBM_FEATURES)
                                    + "; trained on every history zone-hour of 24-hour days (raw target, "
                                      "including days with prices <= 0)",
                     "kind": "fitted", "trained_on": "history", "train_end": train_end,
                     "issued": "latest of its inputs (previous day 24:00 at most); " + issue_note,
                     "params": LGBM_PARAMS, "train_rows": int(len(hist_rows))},
        },
        "value_changes": {
            "mode": "drop days with any price <= 0" if floor is None else f"floor at {floor}",
            "zone_days_in_period": int(total_zd),
            "zone_days_dropped_dst": int(dst.sum()),
            "zone_days_dropped_incomplete": int(incomplete.sum()),
            "zone_days_with_nonpositive_price": int(nonpos.sum()),
            "share_24h_zone_days_with_nonpositive_price": float(nonpos.sum() / (~dst & zd.rt_ok).sum()),
            "zone_days_dropped_nonpositive": int(nonpos.sum()) if floor is None else 0,
            "share_hours_floored": float(floored.mean()),
            "share_batches_floored": float(df.groupby("batch_id").floored.any().mean()),
            "share_batches_tie_jitter": float(batches.tie.mean()),
            "share_rows_tie_jitter": float(tied.mean()),
            "predictions_nonpositive": ("set to NaN" if floor is None else f"floored at {floor}"),
            "share_pred_nan_test": {p: float(df.loc[df.split == "test", f"pred_{p}"].isna().mean())
                                    for p in ("persist", "seasonal", "dayahead", "lgbm")},
        },
        "zones": ZONES,
        "period": {"history": HISTORY, "test": TEST, "warmup_months": [FIRST_MONTH]},
        "seed": seed,
        "floor": floor,
        "notes": ("Times are NYISO prevailing Eastern time. Hourly integrated real-time prices are final "
                  "shortly after each hour. Raw archive zips and a parsed parquet cache live under "
                  "data/raw/electricity/."),
    }
    return DatasetTable(df, meta)
