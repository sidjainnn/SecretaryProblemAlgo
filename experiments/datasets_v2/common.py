"""Shared profiling for every dataset (used by each run_<name>.py; dataset scripts do not edit it).

profile(name, seed) loads the dataset through the registry, validates it, and writes to
results/datasets/<name>/:
  meta.json      sources (URL, download date, SHA-256), predictors, validation report, seed,
                 runtime, git commit
  predictors.csv per predictor, on TEST rows: median |1 - pred/value|, share of rows with error
                 > 0.63 (Algorithm 1 ROSP theta), share of batches whose max error > 0.63 (so a
                 switch happens at some point), share of batches where the top prediction is the
                 true best, blind-trust ratio of sums
  shape.csv      per test batch: n, top-two ratio, number within 90% / 95% of the best,
                 mean/max, Dynkin exact expectation (ratio), so value shapes can be compared
                 across datasets (Task 3 features)
Algorithm comparisons are NOT run here; they belong to the scenario matrix (Part C).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from secretary import datasets as D  # noqa: E402
from secretary.evaluate import cutoff_expected  # noqa: E402

THETA = 0.63


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def predictor_table(tb: D.DatasetTable) -> pd.DataFrame:
    test = tb.df[tb.df.split == "test"]
    rows = []
    for p in tb.predictors:
        c = f"pred_{p}"
        err = (1 - test[c] / test.value).abs()
        per = []
        for _, g in test.groupby("batch_id"):
            if g[c].isna().all():
                continue
            ihat = g[c].idxmax()
            per.append({"max_err": (1 - g[c] / g.value).abs().max(),
                        "top_is_best": float(ihat == g.value.idxmax()),
                        "blind": g.value[ihat], "vmax": g.value.max()})
        per = pd.DataFrame(per)
        rows.append({"predictor": p, "kind": tb.meta["predictors"][p]["kind"],
                     "coverage": float(test[c].notna().mean()),
                     "median_abs_rel_err": float(err.median()),
                     "share_rows_err_gt_theta": float((err > THETA).mean()),
                     "share_batches_max_err_gt_theta": float((per.max_err > THETA).mean()),
                     "share_batches_top_pred_is_best": float(per.top_is_best.mean()),
                     "blind_trust_ratio_of_sums": float(per.blind.sum() / per.vmax.sum())})
    return pd.DataFrame(rows)


def shape_table(tb: D.DatasetTable) -> pd.DataFrame:
    rows = []
    for b, g in tb.batches("test"):
        v = np.sort(g.value.to_numpy())[::-1]
        rows.append({"batch_id": b, "n": len(v), "second_over_best": v[1] / v[0] if len(v) > 1 else np.nan,
                     "n_within_90": int((v >= 0.9 * v[0]).sum()), "n_within_95": int((v >= 0.95 * v[0]).sum()),
                     "mean_over_max": float(v.mean() / v[0]),
                     "dynkin_exact_ratio": cutoff_expected(v, 1 / np.e)["value"] / v[0]})
    return pd.DataFrame(rows)


def profile(name: str, seed: int = 0, **config) -> dict:
    t0 = time.time()
    tb = D.load(name, seed=seed, **config)
    rep = D.validate(tb)
    out = os.path.join(ROOT, "results", "datasets", name)
    os.makedirs(out, exist_ok=True)
    pt, st = predictor_table(tb), shape_table(tb)
    pt.to_csv(os.path.join(out, "predictors.csv"), index=False)
    st.to_csv(os.path.join(out, "shape.csv"), index=False)
    meta = {k: v for k, v in tb.meta.items()}
    meta.update({"validation": rep, "seed": seed, "config": config, "runtime_s": round(time.time() - t0, 1),
                 "git_commit": _git_commit(),
                 "shape_summary": st.drop(columns="batch_id").median(numeric_only=True).round(4).to_dict()})
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(json.dumps(rep, indent=1, default=str))
    print(pt.round(3).to_string(index=False))
    print("median batch shape:", meta["shape_summary"])
    return meta
