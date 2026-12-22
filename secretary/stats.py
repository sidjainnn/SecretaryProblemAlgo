"""Shared statistics for comparing algorithms on batches.

three_metrics: the three numbers every report shows side by side.
    ratio_of_sums     = sum over batches of value hired / sum of batch maxima (the Meeting 4 slides)
    mean_batch_ratio  = mean over batches of (value hired / batch maximum)
    p_best            = mean over batches of P(hire the batch maximum)
paired_bootstrap: difference between two algorithms on the SAME batches (and seeds), resampling
    batches with replacement and keeping all seeds of a batch together.
seed_interval: mean and 95% t-interval of a per-seed summary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as _st

NOISE_GAP = 0.03


def three_metrics(df: pd.DataFrame, value="value", vmax="vmax", p_best="p_best") -> dict:
    return {"ratio_of_sums": float(df[value].sum() / df[vmax].sum()),
            "mean_batch_ratio": float((df[value] / df[vmax]).mean()),
            "p_best": float(df[p_best].mean())}


def _metric(df, metric, value="value", vmax="vmax", p_best="p_best"):
    return three_metrics(df, value, vmax, p_best)[metric]


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, metric: str, *, key=("batch",),
                     n_boot: int = 10_000, seed: int = 0, value="value", vmax="vmax",
                     p_best="p_best") -> dict:
    """a, b: one row per (batch[, seed]) with the same keys. Returns the point difference
    metric(a) - metric(b), a 95% percentile interval from resampling batches, and a
    'within_noise' flag (interval contains 0 and |difference| < NOISE_GAP)."""
    key = list(key)
    m = a.merge(b, on=key + ([vmax] if vmax in a and vmax in b else []), suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("a and b must cover exactly the same batches/seeds")
    batches = m["batch"].unique()
    groups = {bt: np.where(m["batch"].values == bt)[0] for bt in batches}
    va, vb = m[f"{value}_a"].values, m[f"{value}_b"].values
    vm = m[vmax].values
    pa, pb = m[f"{p_best}_a"].values, m[f"{p_best}_b"].values

    def stat(idx):
        if metric == "ratio_of_sums":
            return va[idx].sum() / vm[idx].sum() - vb[idx].sum() / vm[idx].sum()
        if metric == "mean_batch_ratio":
            return float(np.mean(va[idx] / vm[idx] - vb[idx] / vm[idx]))
        if metric == "p_best":
            return float(np.mean(pa[idx] - pb[idx]))
        raise ValueError(metric)

    full = np.arange(len(m))
    point = stat(full)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for r in range(n_boot):
        pick = rng.choice(batches, len(batches), replace=True)
        boots[r] = stat(np.concatenate([groups[bt] for bt in pick]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"metric": metric, "diff": float(point), "lo": float(lo), "hi": float(hi),
            "n_batches": len(batches), "rows": len(m),
            "within_noise": bool(lo <= 0 <= hi and abs(point) < NOISE_GAP)}


def seed_interval(x) -> dict:
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2:
        return {"mean": m, "lo": np.nan, "hi": np.nan, "sd": np.nan, "n": len(x)}
    h = float(_st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": m, "lo": m - h, "hi": m + h, "sd": float(x.std(ddof=1)), "n": len(x)}
