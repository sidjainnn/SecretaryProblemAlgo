"""Real-data pipeline (Part B): Azure LLM inference trace and Manifold popularity markets.

Batches are built exactly as in secretary_batches.py (Meeting 4): one np.random.default_rng(0)
shared in the same call order (Manifold load, Manifold run-jitter, LLM load, LLM run-jitter),
the same sampling fractions, batch sizes, history/train split and 1e-6 tie-breaking jitter.
That script is not modified or imported; its logic is reproduced here so that the predictor
ladder and the per-candidate prophet can be run on the same batches.

Predictor ladder (mentor item 2):
  LLM:      weak     = training median of generated tokens per hour of day
            lgbm     = the Meeting 4 LightGBM (log context, hour of day, day of week)
            lgbm_lag = LightGBM with extra features available at arrival time: mean log generated
                       tokens and mean log context of the last 200 sampled requests that arrived at
                       least LAG_MIN minutes earlier (assumed finished), and the training-period
                       median for the request's context-length bucket.
  Manifold: weak     = history-cohort mean popularity per market family
            provided = the third-party model's prediction (the only feature-based model available;
                       the public file has no question features, so no stronger model can be fit).

Per-candidate distributions for prophet (mentor item 1): value_i = prediction_i * R, with R drawn
from the empirical distribution of actual/predicted on the training (LLM) or history (Manifold)
rows of the same predictor, either pooled ("residual_global") or within the training decile of the
prediction ("residual_binned").
"""
from __future__ import annotations

import io
import os
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
AZURE_URL = ("https://github.com/Azure/AzurePublicDataset/releases/download/"
             "dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv")
MANIFOLD_ZIP = "https://codeload.github.com/cherry8177/manifold_prediction/zip/refs/heads/main"
MANIFOLD_FILE = "manifold_prediction-main/artifacts/manifold-popularity-regression/test_predictions.csv"

LLM_SAMPLE_FRAC = 0.01
LLM_PER_HOUR = 500
LLM_TRAIN_DAYS = 2
PM_BATCH_SIZE = 100
PM_HISTORY_COHORTS = ["2025-Q2", "2025-Q3"]
LAG_MIN = 5
LAG_WINDOW = 200


def _path(name):
    return os.path.join(DATA_DIR, name)


def _ensure(url, path):
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


# ----------------------------------------------------------------------------- Manifold
def load_manifold(rng: np.random.Generator) -> pd.DataFrame:
    """Same rng calls as secretary_batches.load_pm. Returns one row per market with batch, t,
    is_train, actual, pred_provided, market_family, cohort."""
    zpath = _ensure(MANIFOLD_ZIP, _path("manifold.zip"))
    with zipfile.ZipFile(zpath) as z:
        df = pd.read_csv(z.open(MANIFOLD_FILE))
    df = df.rename(columns={"actual_popularity_score_0_100": "actual",
                            "predicted_popularity_score_0_100": "pred_provided"})
    out = []
    for cohort, g in df.groupby("creation_cohort"):
        g = g.sample(frac=1, random_state=int(rng.integers(1e9)))
        for k in range(len(g) // PM_BATCH_SIZE):
            c = g.iloc[k * PM_BATCH_SIZE:(k + 1) * PM_BATCH_SIZE].copy()
            c["batch"] = f"{cohort}-{k + 1:03d}"
            c["t"] = np.sort(rng.random(len(c)))
            c["is_train"] = cohort in PM_HISTORY_COHORTS
            out.append(c)
    b = pd.concat(out)
    b["cohort"] = b.creation_cohort
    return b[["batch", "is_train", "t", "market_id", "market_family", "cohort", "actual", "pred_provided"]]


def manifold_predictors(b: pd.DataFrame) -> list:
    hist = b[b.is_train]
    fam_mean = hist.groupby("market_family").actual.mean()
    b["pred_weak"] = b.market_family.map(fam_mean).fillna(hist.actual.mean())
    return ["weak", "provided"]


# ----------------------------------------------------------------------------- LLM
def _read_llm_sample(rng) -> pd.DataFrame:
    path = _ensure(AZURE_URL, _path("azure_conv_1week.csv"))
    parts = []
    for chunk in pd.read_csv(path, chunksize=2_000_000):
        chunk.columns = [c.strip() for c in chunk.columns]
        parts.append(chunk.sample(frac=LLM_SAMPLE_FRAC, random_state=int(rng.integers(1e9))))
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = pd.to_datetime(df["TIMESTAMP"], utc=True, format="mixed")
    df = df.sort_values("ts").reset_index(drop=True)
    df["hour"] = df.ts.dt.floor("h")
    start = df.ts.min().floor("D")
    df["is_train"] = df.ts < start + pd.Timedelta(days=LLM_TRAIN_DAYS)
    return df


def _lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features known at arrival: statistics of sampled requests that arrived >= LAG_MIN earlier."""
    ts = df.ts.values.astype("datetime64[ns]").astype(np.int64)
    lg = np.log1p(df.GeneratedTokens.values.astype(float))
    lc = np.log1p(df.ContextTokens.values.astype(float))
    cg = np.concatenate([[0.0], np.cumsum(lg)])
    cc = np.concatenate([[0.0], np.cumsum(lc)])
    j = np.searchsorted(ts, ts - LAG_MIN * 60 * 10**9, side="right")   # rows [0, j) are old enough
    i0 = np.maximum(j - LAG_WINDOW, 0)
    cnt = np.maximum(j - i0, 1)
    recent_g = np.where(j > 0, (cg[j] - cg[i0]) / cnt, np.nan)
    recent_c = np.where(j > 0, (cc[j] - cc[i0]) / cnt, np.nan)
    return pd.DataFrame({"recent_log_gen": recent_g, "recent_log_ctx": recent_c}, index=df.index)


def llm_fit_predictors(df: pd.DataFrame) -> dict:
    """Fit the three LLM predictors on training rows; return predictions for all rows plus test
    metrics (MAE of log1p generated tokens on non-training rows)."""
    import lightgbm as lgb
    y = np.log1p(df.GeneratedTokens.astype(float))
    tr = df.is_train.values
    preds = {}
    # weak: training median per hour of day
    hod = df.ts.dt.hour
    med = df[tr].groupby(hod[tr]).GeneratedTokens.median()
    preds["weak"] = hod.map(med).fillna(df[tr].GeneratedTokens.median()).astype(float).clip(lower=1).values
    # lgbm: Meeting 4 model
    X = pd.DataFrame({"log_context": np.log1p(df.ContextTokens),
                      "hour_of_day": df.ts.dt.hour, "day_of_week": df.ts.dt.dayofweek})
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)
    m.fit(X[tr], y[tr])
    preds["lgbm"] = np.expm1(m.predict(X)).clip(min=1)
    # lgbm_lag: extra arrival-time features
    lag = _lag_features(df)
    bucket = pd.qcut(np.log1p(df.ContextTokens), 20, labels=False, duplicates="drop")
    bmed = pd.Series(y[tr].values, index=df.index[tr]).groupby(bucket[tr]).median()
    X2 = X.assign(recent_log_gen=lag.recent_log_gen, recent_log_ctx=lag.recent_log_ctx,
                  bucket_median=bucket.map(bmed).astype(float))
    m2 = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=50,
                           verbose=-1)
    m2.fit(X2[tr], y[tr])
    preds["lgbm_lag"] = np.expm1(m2.predict(X2)).clip(min=1)
    metrics = {}
    for k, p in preds.items():
        lp = np.log1p(p)
        metrics[k] = {"test_mae_log": float(np.mean(np.abs(lp[~tr] - y[~tr]))),
                      "test_median_abs_rel_err": float(np.median(np.abs(1 - p[~tr] / df.GeneratedTokens.values[~tr]))),
                      "test_share_err_gt_0.63": float(np.mean(np.abs(1 - p[~tr] / df.GeneratedTokens.values[~tr]) > 0.63))}
    return {"preds": preds, "metrics": metrics}


def load_llm(rng: np.random.Generator) -> tuple:
    """Same rng calls as secretary_batches.load_llm (model fitting uses no rng). Returns
    (batches dataframe with pred_<name> columns, predictor metrics)."""
    df = _read_llm_sample(rng)
    fit = llm_fit_predictors(df)
    for k, p in fit["preds"].items():
        df[f"pred_{k}"] = p
    df["actual"] = df.GeneratedTokens.astype(float)
    out = []
    for h, g in df.groupby("hour"):
        if len(g) < LLM_PER_HOUR:
            continue
        g = g.sample(LLM_PER_HOUR, random_state=int(rng.integers(1e9))).sort_values("ts")
        g = g.assign(batch=h.strftime("%Y-%m-%d %H:00"), t=(g.ts - h).dt.total_seconds() / 3600.0)
        out.append(g)
    b = pd.concat(out)
    cols = ["batch", "is_train", "t", "ContextTokens", "actual"] + [f"pred_{k}" for k in fit["preds"]]
    return b[cols].copy(), fit["metrics"], df


def jitter(b: pd.DataFrame, rng: np.random.Generator, pred_cols: list) -> pd.DataFrame:
    """Same two rng.random(len) calls as secretary_batches.run; the predicted-jitter array is
    applied to every predictor column (Meeting 4 had one predictor)."""
    b = b.copy()
    b["actual"] = b["actual"] + rng.random(len(b)) * 1e-6
    jp = rng.random(len(b)) * 1e-6
    for c in pred_cols:
        b[c] = b[c] + jp
    return b


def load_all(seed: int = 0, with_llm: bool = True):
    """Reproduce the Meeting 4 rng sequence exactly: Manifold load, Manifold jitter, LLM load,
    LLM jitter. Returns dict with 'manifold', 'llm' (if requested) and LLM predictor metrics."""
    rng = np.random.default_rng(seed)
    pm = load_manifold(rng)
    pm_preds = manifold_predictors(pm)
    pm = jitter(pm, rng, [f"pred_{k}" for k in pm_preds])
    out = {"manifold": pm, "manifold_predictors": pm_preds}
    if with_llm:
        llm, metrics, raw = load_llm(rng)
        llm_preds = [c[5:] for c in llm.columns if c.startswith("pred_")]
        llm = jitter(llm, rng, [f"pred_{k}" for k in llm_preds])
        out.update({"llm": llm, "llm_predictors": llm_preds, "llm_metrics": metrics, "llm_raw": raw})
    return out


# ----------------------------------------------------------------------------- distributions
class ScaledEmpirical:
    """Distribution of pred * R where R follows the empirical distribution of `ratios`.
    Implements cdf, ppf and rvs (enough for the prophet plug-in)."""

    def __init__(self, pred: float, ratios_sorted: np.ndarray, upper: float = np.inf):
        self.pred = float(pred)
        self.r = ratios_sorted
        self.upper = upper          # known cap on the value (e.g. popularity score <= 100)

    def cdf(self, x):
        x = np.asarray(x, float)
        c = np.searchsorted(self.r, x / self.pred, side="right") / len(self.r)
        return np.where(x >= self.upper, 1.0, c)

    def ppf(self, q):
        q = np.clip(np.asarray(q, float), 0, 1)
        k = np.clip(np.ceil(q * len(self.r)).astype(int) - 1, 0, len(self.r) - 1)
        return np.minimum(self.pred * self.r[k], self.upper)

    def rvs(self, random_state=None):
        rng = random_state if random_state is not None else np.random.default_rng()
        return min(self.pred * self.r[rng.integers(len(self.r))], self.upper)


class ShiftedEmpirical:
    """Distribution of clip(pred + E, lower, upper) where E follows the empirical distribution of
    additive residuals (actual - pred). Suited to bounded scores (e.g. popularity 0-100)."""

    def __init__(self, pred: float, resid_sorted: np.ndarray, lower: float = -np.inf, upper: float = np.inf):
        self.pred = float(pred)
        self.e = resid_sorted
        self.lower, self.upper = lower, upper

    def cdf(self, x):
        x = np.asarray(x, float)
        c = np.searchsorted(self.e, x - self.pred, side="right") / len(self.e)
        return np.where(x >= self.upper, 1.0, np.where(x < self.lower, 0.0, c))

    def ppf(self, q):
        q = np.clip(np.asarray(q, float), 0, 1)
        k = np.clip(np.ceil(q * len(self.e)).astype(int) - 1, 0, len(self.e) - 1)
        return np.clip(self.pred + self.e[k], self.lower, self.upper)

    def rvs(self, random_state=None):
        rng = random_state if random_state is not None else np.random.default_rng()
        return float(np.clip(self.pred + self.e[rng.integers(len(self.e))], self.lower, self.upper))


@dataclass
class ResidualModel:
    """Residual-ratio model fitted on training rows of one predictor."""
    kind: str               # "residual_global" or "residual_binned"
    edges: np.ndarray       # prediction-bin edges (binned) or empty
    ratios: list            # sorted ratio arrays, one per bin (one for global)
    source: str
    upper: float = np.inf
    cap_mode: str = "clip"  # "clip": values above the cap become the cap (a point mass at the cap);
    #                         "condition": the distribution is conditioned on value <= cap

    def _ratio_arrays(self, preds):
        if self.kind == "residual_global":
            return [self.ratios[0]] * len(preds)
        k = np.clip(np.searchsorted(self.edges, preds, side="right") - 1, 0, len(self.ratios) - 1)
        return [self.ratios[j] for j in k]

    def dists(self, preds: np.ndarray) -> list:
        if self.cap_mode == "condition" and self.kind != "additive_binned" and self.upper < np.inf:
            out = []
            for p, r in zip(preds, self._ratio_arrays(preds)):
                keep = r[r <= self.upper / p]
                out.append(ScaledEmpirical(p, keep if len(keep) else r, np.inf if len(keep) else self.upper))
            return out
        if self.kind == "additive_binned":
            k = np.clip(np.searchsorted(self.edges, preds, side="right") - 1, 0, len(self.ratios) - 1)
            return [ShiftedEmpirical(p, self.ratios[j], 1e-9, self.upper) for p, j in zip(preds, k)]
        if self.kind == "residual_global":
            return [ScaledEmpirical(p, self.ratios[0], self.upper) for p in preds]
        k = np.clip(np.searchsorted(self.edges, preds, side="right") - 1, 0, len(self.ratios) - 1)
        return [ScaledEmpirical(p, self.ratios[j], self.upper) for p, j in zip(preds, k)]


def fit_residual_model(actual: np.ndarray, pred: np.ndarray, kind: str, source: str,
                       n_bins: int = 10, upper: float = np.inf, cap_mode: str = "clip") -> ResidualModel:
    if kind == "additive_binned":
        ratio = np.asarray(actual, float) - np.asarray(pred, float)      # additive residuals
    else:
        ratio = np.asarray(actual, float) / np.asarray(pred, float)
    if upper < np.inf:
        source += (f"; values truncated at the known cap {upper:g}" if cap_mode == "clip" else
                   f"; distribution conditioned on value <= {upper:g}")
    if kind == "residual_global":
        return ResidualModel(kind, np.array([]), [np.sort(ratio)], source, upper, cap_mode)
    edges = np.quantile(pred, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    k = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, n_bins - 1)
    return ResidualModel(kind, edges, [np.sort(ratio[k == j]) for j in range(n_bins)], source, upper, cap_mode)
