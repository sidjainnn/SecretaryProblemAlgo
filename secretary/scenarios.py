"""Scenario transforms: turn a batch (real or synthetic) into labelled variants along the axes of
the scenario matrix (Part C). This module only BUILDS variants; running algorithms on them is
done by the matrix runner later.

A Batch holds one instance: true values v, predictions vhat (NaN = no prediction for that
candidate), arrival times t in [0, 1] (or None = "draw uniformly at random", the ROSP model), and
a dict of labels describing how it was made. Every transform returns a NEW Batch and never
modifies its input. Every transform that sets a prediction-error level guarantees it exactly,
using the papers' error measure eps = max_i |1 - vhat_i / v_i| (checked by tests).

Axes and transforms
  value shape         value_shape(v) -> label ("standout", "near_best", "heavy_tail", "ties_or_cap", "middle")
  predictor quality   noisy(b, sigma), exact_eps(b, eps), oracle(b)
  error structure     underpredict_best, overpredict_ihat, irrelevant_bad, bias,
                      time_correlated, heavy_tailed_errors
  arrival order       order(b, kind) with kind in ORDERS; "cosp" only tags the batch, because in
                      COSP the algorithm sets the arrival times itself
  batch size          subsample(b, n)
  distribution shift  shift_split(table, history, test) on a DatasetTable (by batch_start)
  partial predictions keep_top_k(b, k), missing_at_random(b, p); to_instance needs an explicit
                      fill policy for missing predictions (no silent default)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from .core import Instance

ORDERS = ("real", "random", "ascending", "descending", "best_first", "best_last", "cosp")
SHAPES = ("standout", "near_best", "heavy_tail", "ties_or_cap", "middle")


@dataclass
class Batch:
    v: np.ndarray
    vhat: np.ndarray
    t: Optional[np.ndarray] = None
    labels: dict = field(default_factory=dict)
    batch_id: str = ""

    def __post_init__(self):
        self.v = np.asarray(self.v, float)
        self.vhat = np.asarray(self.vhat, float)
        if self.t is not None:
            self.t = np.asarray(self.t, float)
            if self.t.shape != self.v.shape or self.t.min() < 0 or self.t.max() > 1:
                raise ValueError("t must match v and lie in [0, 1]")
        if self.v.shape != self.vhat.shape or self.v.ndim != 1 or len(self.v) < 1:
            raise ValueError("v and vhat must be 1-d arrays of equal length")
        if np.any(self.v <= 0) or not np.all(np.isfinite(self.v)):
            raise ValueError("values must be finite and > 0")
        p = self.vhat[~np.isnan(self.vhat)]
        if np.any(p <= 0) or not np.all(np.isfinite(p)):
            raise ValueError("predictions must be > 0 where present")

    @property
    def n(self) -> int:
        return len(self.v)

    @property
    def errors(self) -> np.ndarray:
        return np.abs(1.0 - self.vhat / self.v)

    @property
    def eps(self) -> float:
        """Max error over candidates that have a prediction."""
        e = self.errors
        return float(np.nanmax(e)) if np.any(~np.isnan(e)) else float("nan")

    @property
    def i_star(self) -> int:
        return int(np.argmax(self.v))

    @property
    def i_hat(self) -> int:
        return int(np.nanargmax(self.vhat))

    def _with(self, label_key, label_value, **changes) -> "Batch":
        labels = dict(self.labels)
        labels[label_key] = label_value
        return replace(self, labels=labels, **changes)


def from_frame(g: pd.DataFrame, pred: str, batch_id: str = "") -> Batch:
    """Batch from one batch of a DatasetTable (columns value, t, pred_<pred>), in arrival order."""
    g = g.sort_values("t")
    return Batch(g.value.to_numpy(), g[f"pred_{pred}"].to_numpy(float), g.t.to_numpy(),
                 {"predictor": pred, "order": "real"}, batch_id)


# ----------------------------------------------------------------------------- value shape
def shape_features(v) -> dict:
    s = np.sort(np.asarray(v, float))[::-1]
    return {"second_over_best": s[1] / s[0] if len(s) > 1 else 0.0,
            "n_within_95": int((s >= 0.95 * s[0]).sum()),
            "max_over_median": s[0] / np.median(s),
            "tied_max": bool(len(s) > 1 and np.isclose(s[1], s[0], rtol=1e-6, atol=0))}


def value_shape(v, *, standout_gap: float = 0.8, near_best_k: int = 3, heavy_ratio: float = 10.0) -> str:
    """One label per batch, checked in this order:
    ties_or_cap  the top two values are equal up to 1e-6 (ties or a hard cap)
    standout     second best / best < standout_gap (the best is clearly separated)
    near_best    at least near_best_k candidates within 95% of the best
    heavy_tail   best / median > heavy_ratio
    middle       none of the above
    The thresholds are fixed defaults, not fitted to any dataset."""
    f = shape_features(v)
    if f["tied_max"]:
        return "ties_or_cap"
    if f["second_over_best"] < standout_gap:
        return "standout"
    if f["n_within_95"] >= near_best_k:
        return "near_best"
    if f["max_over_median"] > heavy_ratio:
        return "heavy_tail"
    return "middle"


# ----------------------------------------------------------------------------- predictor quality
def oracle(b: Batch) -> Batch:
    """Perfect predictions (eps = 0)."""
    return b._with("predictor", "oracle", vhat=b.v.copy())


def noisy(b: Batch, sigma: float, rng: np.random.Generator) -> Batch:
    """vhat = v * exp(sigma * Z), Z ~ N(0, 1) i.i.d. sigma = 0 gives the oracle."""
    vh = b.v * np.exp(sigma * rng.standard_normal(b.n))
    return b._with("predictor", f"lognormal_sigma={sigma:g}", vhat=vh)


def exact_eps(b: Batch, eps: float, rng: np.random.Generator) -> Batch:
    """Predictions with max error exactly eps: each vhat_i = v_i * (1 + u_i), u_i ~ U[-e, e] with
    e = min(eps, 1 - 1e-9) below, eps above; one random candidate gets error exactly eps (upward
    if eps >= 1, since a downward error of 1 or more would make vhat <= 0)."""
    lo = -min(eps, 1 - 1e-9)
    u = rng.uniform(lo, eps, b.n)
    j = rng.integers(b.n)
    u[j] = eps if (eps >= 1 or rng.random() < 0.5) else -eps
    return b._with("predictor", f"exact_eps={eps:g}", vhat=b.v * (1 + u))


# ----------------------------------------------------------------------------- error structure
def _require_full(b: Batch):
    if np.any(np.isnan(b.vhat)):
        raise ValueError("this transform needs a prediction for every candidate")


def underpredict_best(b: Batch, eps: float) -> Batch:
    """The true best gets vhat = (1 - eps) v (it looks worse than it is). Others unchanged."""
    _require_full(b)
    if not 0 <= eps < 1:
        raise ValueError("eps must be in [0, 1)")
    vh = b.vhat.copy()
    vh[b.i_star] = (1 - eps) * b.v[b.i_star]
    return b._with("error", f"underpredict_best={eps:g}", vhat=vh)


def overpredict_ihat(b: Batch, eps: float, target: Optional[int] = None) -> Batch:
    """A non-best candidate (default: the second most valuable) gets vhat = (1 + eps) v, so it is
    over-predicted; if that makes it the top prediction it becomes i-hat."""
    _require_full(b)
    order = np.argsort(-b.v)
    j = int(order[1]) if target is None else int(target)
    if j == b.i_star:
        raise ValueError("target must not be the true best")
    vh = b.vhat.copy()
    vh[j] = (1 + eps) * b.v[j]
    return b._with("error", f"overpredict_ihat={eps:g}", vhat=vh)


def irrelevant_bad(b: Batch, eps: float) -> Batch:
    """The LOWEST-value candidate gets error exactly eps (upward); every other prediction becomes
    exact. So eps(batch) = eps, but the bad prediction is on a candidate that cannot matter.
    Note: if (1 + eps) v_min exceeds v_max, that candidate becomes the top prediction (i-hat);
    callers who want it irrelevant should keep eps < v_max / v_min - 1."""
    vh = b.v.copy()
    j = int(np.argmin(b.v))
    vh[j] = (1 + eps) * b.v[j]
    return b._with("error", f"irrelevant_bad={eps:g}", vhat=vh)


def bias(b: Batch, factor: float) -> Batch:
    """Every prediction multiplied by factor (systematic over- or under-prediction). Rankings of
    predictions are unchanged."""
    if factor <= 0:
        raise ValueError("factor must be > 0")
    return b._with("error", f"bias={factor:g}", vhat=b.vhat * factor)


def time_correlated(b: Batch, sigma: float, rho: float, rng: np.random.Generator) -> Batch:
    """Log-errors follow an AR(1) process in arrival order (correlation rho between consecutive
    arrivals, marginal sd sigma): predictions are good or bad in runs, like weather regimes.
    Uses b.t for the order (needs fixed arrival times)."""
    if b.t is None:
        raise ValueError("time_correlated needs fixed arrival times")
    idx = np.argsort(b.t)
    z = np.empty(b.n)
    z[0] = rng.standard_normal()
    for k in range(1, b.n):
        z[k] = rho * z[k - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
    e = np.empty(b.n)
    e[idx] = sigma * z
    return b._with("error", f"time_correlated_sigma={sigma:g}_rho={rho:g}", vhat=b.v * np.exp(e))


def heavy_tailed_errors(b: Batch, scale: float, df: float, rng: np.random.Generator) -> Batch:
    """Log-errors are Student-t with df degrees of freedom times scale: most predictions are
    close, a few are far off (price spikes)."""
    e = scale * rng.standard_t(df, b.n)
    return b._with("error", f"student_t_scale={scale:g}_df={df:g}", vhat=b.v * np.exp(e))


# ----------------------------------------------------------------------------- arrival order
def order(b: Batch, kind: str, rng: Optional[np.random.Generator] = None) -> Batch:
    """Set arrival times.
    real        keep b.t (must exist)
    random      t = None: the evaluator draws i.i.d. Uniform(0, 1) times (ROSP)
    ascending / descending   values arrive in increasing / decreasing order (evenly spaced times)
    best_first / best_last   the true best arrives first / last, others in random order
    cosp        t = None and the batch is tagged; the algorithm chooses arrival times itself"""
    if kind not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    if kind == "real":
        if b.t is None:
            raise ValueError("no real arrival times in this batch")
        return b._with("order", "real")
    if kind in ("random", "cosp"):
        return b._with("order", kind, t=None)
    grid = (np.arange(b.n) + 0.5) / b.n
    if kind == "ascending":
        rank = np.argsort(np.argsort(b.v))
    elif kind == "descending":
        rank = np.argsort(np.argsort(-b.v))
    else:
        if rng is None:
            raise ValueError(f"{kind} needs an rng for the other candidates")
        others = [i for i in range(b.n) if i != b.i_star]
        perm = list(rng.permutation(others))
        seq = [b.i_star] + perm if kind == "best_first" else perm + [b.i_star]
        rank = np.empty(b.n, int)
        rank[np.array(seq)] = np.arange(b.n)
    return b._with("order", kind, t=grid[rank])


# ----------------------------------------------------------------------------- batch size
def subsample(b: Batch, n: int, rng: np.random.Generator) -> Batch:
    """A uniformly random subset of n candidates (arrival times kept for those candidates)."""
    if n > b.n:
        raise ValueError(f"cannot take {n} of {b.n} candidates")
    keep = np.sort(rng.choice(b.n, n, replace=False))
    return b._with("n", n, v=b.v[keep], vhat=b.vhat[keep], t=None if b.t is None else b.t[keep])


# ----------------------------------------------------------------------------- partial predictions
def keep_top_k(b: Batch, k: int) -> Batch:
    """Only the k highest predictions are kept; the rest become NaN (the two-prediction model of
    Chen and Tang when k = 2)."""
    _require_full(b)
    vh = np.full(b.n, np.nan)
    top = np.argsort(-b.vhat)[:k]
    vh[top] = b.vhat[top]
    return b._with("partial", f"top_{k}", vhat=vh)


def missing_at_random(b: Batch, p: float, rng: np.random.Generator) -> Batch:
    """Each prediction is dropped independently with probability p (at least one is kept)."""
    vh = b.vhat.copy()
    drop = rng.random(b.n) < p
    if drop.all():
        drop[rng.integers(b.n)] = False
    vh[drop] = np.nan
    return b._with("partial", f"missing_p={p:g}", vhat=vh)


# ----------------------------------------------------------------------------- distribution shift
def shift_split(table, history: tuple, test: tuple):
    """Re-split a DatasetTable by batch_start: history batches start in [history[0], history[1]),
    test batches in [test[0], test[1]); other batches are dropped. Requires history to end no
    later than test begins. Predictors already fitted by the loader keep their original training
    window, so for a true shift study the dataset must be loaded with a matching history (the
    caller states which). Returns a new DatasetTable."""
    from .datasets import DatasetTable
    h0, h1 = pd.Timestamp(history[0]), pd.Timestamp(history[1])
    s0, s1 = pd.Timestamp(test[0]), pd.Timestamp(test[1])
    if h1 > s0:
        raise ValueError("history must end no later than test begins")
    df = table.df.copy()
    start = pd.to_datetime(df.batch_start)
    df["split"] = np.where((start >= h0) & (start < h1), "history",
                           np.where((start >= s0) & (start < s1), "test", None))
    df = df[df.split.notna()].copy()
    meta = dict(table.meta)
    meta["shift_split"] = {"history": [str(h0.date()), str(h1.date())], "test": [str(s0.date()), str(s1.date())]}
    return DatasetTable(df, meta)


# ----------------------------------------------------------------------------- to Instance
FILL_POLICIES = ("drop", "min_pred", "error")


def to_instance(b: Batch, fill: str = "error", rng: Optional[np.random.Generator] = None,
                jitter: float = 1e-9) -> tuple[Instance, np.ndarray]:
    """Convert to a core.Instance (needs distinct, positive values and predictions everywhere).
    Missing predictions need an explicit policy:
      error     raise if any prediction is missing (default)
      drop      drop candidates with no prediction (changes n and possibly the best)
      min_pred  give them the smallest present prediction times 0.5 (never i-hat; their error is
                then large, which triggers eps-based switching: state this when used)
    Ties are broken by a relative jitter of at most `jitter` (needs rng when ties exist).
    Returns (instance, kept_index) so arrival times can be aligned: t[kept_index]."""
    if fill not in FILL_POLICIES:
        raise ValueError(f"fill must be one of {FILL_POLICIES}")
    v, vh = b.v.copy(), b.vhat.copy()
    keep = np.arange(b.n)
    miss = np.isnan(vh)
    if miss.any():
        if fill == "error":
            raise ValueError("missing predictions; choose fill='drop' or 'min_pred'")
        if fill == "drop":
            keep = keep[~miss]
            v, vh = v[keep], vh[keep]
        else:
            vh[miss] = 0.5 * np.nanmin(vh)
    for x in (v, vh):
        if len(np.unique(x)) < len(x):
            if rng is None:
                raise ValueError("ties present; pass rng to break them")
            x += rng.random(len(x)) * jitter * x
    name = ",".join(f"{k}={val}" for k, val in sorted(b.labels.items()))
    return Instance(v, vh, name=name or b.batch_id), keep
