"""Shared dataset layer: one interface for every real dataset.

A dataset module lives in this package, defines a loader and registers it:

    from . import register, DatasetTable

    @register("electricity")
    def load(seed: int = 0, **config) -> DatasetTable:
        ...

Modules are discovered automatically (pkgutil), so adding a dataset never edits this file.

DatasetTable.df has one row per candidate with REQUIRED columns
    batch_id     str   one instance (one hire)
    batch_start  sortable (timestamp or ISO string)   when the batch begins; same for all its rows
    t            float in [0, 1]   arrival time within the batch (real time scaled, or random)
    value        float > 0         the true value v_i
    split        "history" | "test"   whole batches, history strictly before test in batch_start
    pred_<name>  float > 0 or NaN  one column per predictor (NaN = no prediction for that row)
and OPTIONAL columns
    q<level>_<name>   quantile predictions (for example q10_dayahead, q90_dayahead)
    any other metadata column (kept, ignored by the checks).

DatasetTable.meta is a dict with REQUIRED keys
    name, description, value_definition, order ("random" | "chronological"),
    sources: [{"url", "downloaded", "file", "sha256"}],
    predictors: {name: {"description", "kind", "trained_on", "train_end"}}, where kind is one of
        "external"   published forecast issued before the value is known (no fitting by us)
        "fitted"     fitted by us; trained_on must be "history" and train_end must be <= the first
                     test batch_start
        "rule"       a fixed rule using only information available at decision time
                     (persistence, climatology from history)
    and OPTIONAL: notes, value_changes (share of values clipped or changed, and how).

validate(table) runs every check below and returns a report dict; it raises DatasetError on the
first hard failure. Shared tests run it on every registered dataset.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import importlib
import os
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(ROOT, "data", "raw")
REQUIRED_COLS = ("batch_id", "batch_start", "t", "value", "split")
REQUIRED_META = ("name", "description", "value_definition", "order", "sources", "predictors")
PREDICTOR_KINDS = ("external", "fitted", "rule")

_REGISTRY: dict[str, Callable] = {}
_DISCOVERED = False


class DatasetError(ValueError):
    pass


@dataclass
class DatasetTable:
    df: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def predictors(self) -> list[str]:
        return [c[5:] for c in self.df.columns if c.startswith("pred_")]

    def batches(self, split: str | None = None):
        """Yield (batch_id, frame sorted by t) for one split or all."""
        d = self.df if split is None else self.df[self.df.split == split]
        for b, g in d.groupby("batch_id", sort=False):
            yield b, g.sort_values("t")


# ----------------------------------------------------------------------------- registry
def register(name: str):
    def deco(fn):
        if name in _REGISTRY and _REGISTRY[name] is not fn:
            raise DatasetError(f"dataset {name!r} registered twice")
        _REGISTRY[name] = fn
        fn.dataset_name = name
        return fn
    return deco


def discover() -> list[str]:
    """Import every module in this package so each registers itself."""
    global _DISCOVERED
    if not _DISCOVERED:
        for m in pkgutil.iter_modules(__path__):
            if not m.name.startswith("_"):
                importlib.import_module(f"{__name__}.{m.name}")
        _DISCOVERED = True
    return sorted(_REGISTRY)


def names() -> list[str]:
    return discover()


def load(name: str, seed: int = 0, **config) -> DatasetTable:
    discover()
    if name not in _REGISTRY:
        raise DatasetError(f"unknown dataset {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](seed=seed, **config)


# ----------------------------------------------------------------------------- raw-data cache
def raw_path(dataset: str, filename: str) -> str:
    d = os.path.join(RAW_DIR, dataset)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, filename)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dataset: str, filename: str, timeout: int = 120) -> dict:
    """Download url to data/raw/<dataset>/<filename> unless cached. Returns a source record
    {"url", "downloaded", "file", "sha256"} for meta['sources']. The download date is the file's
    modification time, so a cached file keeps its original date."""
    path = raw_path(dataset, filename)
    if not os.path.exists(path):
        import requests
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "secretary-research-toolkit"})
        r.raise_for_status()
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(r.content)
        os.replace(tmp, path)
    when = _dt.datetime.fromtimestamp(os.path.getmtime(path), _dt.timezone.utc).date().isoformat()
    return {"url": url, "downloaded": when, "file": os.path.relpath(path, ROOT), "sha256": sha256_file(path)}


def verify_sources(meta: dict) -> list[str]:
    """Recompute the hash of every cached source file; return the files whose hash differs.
    Missing files are reported too (they would be re-downloaded on the next load)."""
    bad = []
    for s in meta.get("sources", []):
        p = os.path.join(ROOT, s["file"])
        if not os.path.exists(p) or sha256_file(p) != s["sha256"]:
            bad.append(s["file"])
    return bad


# ----------------------------------------------------------------------------- tie handling
def break_ties(values: np.ndarray, rng: np.random.Generator, scale: float = 1e-6) -> np.ndarray:
    """Add uniform noise in [0, scale) times max(|v|, 1) to make values distinct (the papers
    assume distinct values). Use the same rng sequence every time for reproducibility."""
    v = np.asarray(values, float)
    return v + rng.random(len(v)) * scale * np.maximum(np.abs(v), 1.0)


# ----------------------------------------------------------------------------- validation
def _fail(msg):
    raise DatasetError(msg)


def validate(table: DatasetTable, *, require_distinct: bool = True) -> dict:
    """Every hard check; returns a report with soft statistics (ties, sizes, missing preds)."""
    df, meta = table.df, table.meta
    for c in REQUIRED_COLS:
        if c not in df.columns:
            _fail(f"missing column {c!r}")
    for k in REQUIRED_META:
        if k not in meta:
            _fail(f"missing meta key {k!r}")
    if meta["order"] not in ("random", "chronological"):
        _fail("meta['order'] must be 'random' or 'chronological'")
    preds = table.predictors
    if not preds:
        _fail("no pred_<name> column")
    if set(preds) != set(meta["predictors"]):
        _fail(f"predictor columns {sorted(preds)} != meta['predictors'] {sorted(meta['predictors'])}")
    if not set(df.split.unique()) <= {"history", "test"} or (df.split == "test").sum() == 0:
        _fail("split must be 'history'/'test' with at least one test batch")
    v = df.value.to_numpy(float)
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        _fail("values must be finite and > 0")
    t = df.t.to_numpy(float)
    if not np.all(np.isfinite(t)) or t.min() < 0 or t.max() > 1:
        _fail("t must lie in [0, 1]")
    for p in preds:
        x = df[f"pred_{p}"].to_numpy(float)
        ok = ~np.isnan(x)
        if np.any(~np.isfinite(x[ok])) or np.any(x[ok] <= 0):
            _fail(f"pred_{p} must be > 0 where present")
    try:
        pd.to_datetime(df.batch_start.iloc[:1])
    except Exception:
        _fail("batch_start must be a timestamp or ISO date string")
    g = df.groupby("batch_id")
    if (g.split.nunique() > 1).any():
        _fail("a batch spans both splits")
    if (g.batch_start.nunique() > 1).any():
        _fail("batch_start differs within a batch")
    starts = g.agg(start=("batch_start", "first"), split=("split", "first"))
    starts["start"] = pd.to_datetime(starts.start)
    test_start = starts[starts.split == "test"].start.min()
    if (starts.split == "history").any():
        hist_end = starts[starts.split == "history"].start.max()
        if not hist_end < test_start:
            _fail(f"history batch starting {hist_end} is not before the first test batch {test_start}")
    for p, info in meta["predictors"].items():
        for k in ("description", "kind"):
            if k not in info:
                _fail(f"predictor {p}: missing {k!r}")
        if info["kind"] not in PREDICTOR_KINDS:
            _fail(f"predictor {p}: kind must be one of {PREDICTOR_KINDS}")
        if info["kind"] == "fitted":
            if info.get("trained_on") != "history":
                _fail(f"fitted predictor {p} must have trained_on='history'")
            te = info.get("train_end")
            if te is None or not (_cmp(te, test_start) <= 0):
                _fail(f"fitted predictor {p}: train_end {te} must be <= first test batch_start {test_start}")
    for s in meta["sources"]:
        for k in ("url", "downloaded", "file", "sha256"):
            if k not in s:
                _fail(f"source record missing {k!r}")
    sizes = g.size()
    dup = g.value.apply(lambda x: x.duplicated().any())
    if require_distinct and dup.any():
        _fail(f"{int(dup.sum())} batches have tied values; call break_ties and report the tie share")
    tied_max = g.value.apply(lambda x: (np.isclose(x, x.max(), rtol=1e-9, atol=0)).sum() > 1)
    return {
        "name": meta["name"], "rows": len(df), "batches": int(len(sizes)),
        "test_batches": int((starts.split == "test").sum()),
        "history_batches": int((starts.split == "history").sum()),
        "n_min_median_max": [int(sizes.min()), int(sizes.median()), int(sizes.max())],
        "predictors": preds,
        "missing_pred_share": {p: float(df[f"pred_{p}"].isna().mean()) for p in preds},
        "batches_with_near_tied_max": float(tied_max.mean()),
        "order": meta["order"],
    }


def _cmp(a, b):
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return -1 if a < b else (0 if a == b else 1)
