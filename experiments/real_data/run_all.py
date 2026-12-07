"""Part B: the mentor's requests on real data (Azure LLM trace, Manifold markets).

For every dataset and every predictor in the ladder, on the TEST batches (same batches as
Meeting 4):
  - learning-augmented plug-ins (Dynkin, blind trust, FY, FY refined, Karisani ROSP) with the
    real arrival times; per-batch ratio E[value]/v*,
  - prophet with per-candidate distributions (residual_global, residual_binned) fitted on the
    training/history rows of the same predictor, plus the Meeting 4 pooled threshold for
    reference only (the mentor rejected it),
  - switch-log rows (shared schema) to results/switch_log/real_<dataset>_<predictor>.csv,
  - a semi-synthetic ladder: real values, predictions v * exp(sigma Z), to show the effect of
    predictor quality on the same value distributions.
Karisani COSP is not run: it needs to set ihat's arrival time, which real arrival times do not allow.

Output: results/real_data/ (summary.md, per_batch.csv, predictor_metrics.json, meta.json).
Raw data is downloaded to data/ (gitignored).
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from secretary import realdata as R
from secretary.algorithms import BlindTrust, Dynkin, FujiiYoshida, FujiiYoshidaRefined, Karisani, Prophet
from secretary.core import Algorithm, Instance, run
from secretary.switchlog import row_for_run, write_csv
from secretary.viz.summary import switch_report

OUT = os.path.join(ROOT, "results", "real_data")
SWITCH = os.path.join(ROOT, "results", "switch_log")
os.makedirs(OUT, exist_ok=True)
os.makedirs(SWITCH, exist_ok=True)
SEED = 0
SEMI_SIGMAS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
Z95 = 1.959963984540054


class PooledThreshold(Algorithm):
    """Meeting 4 prophet baseline: one threshold = median of the training-batch maxima."""
    name = "prophet_pooled_meeting4"

    def __init__(self, T):
        self.T = T

    def reset(self, vhat, dists=None):
        pass

    def step(self, i, t, v):
        return 1.0 if v >= self.T else 0.0


def ci(x):
    x = np.asarray(x, float)
    m = float(x.mean())
    h = Z95 * float(x.std(ddof=1)) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return m, m - h, m + h


DESC = {"residual_global": "value = pred x ratio, ratios pooled",
        "residual_binned": "value = pred x ratio, ratios per training decile of the prediction",
        "additive_binned": "value = pred + residual, residuals per training decile of the prediction"}
VALUE_CAP = {"manifold": 100.0 + 1e-5}   # popularity is a 0-100 score by construction (+ jitter)


def evaluate_dataset(name, b, predictors, rng):
    """Returns per-batch rows, switch-log rows per predictor, prophet calibration rows."""
    train, test = b[b.is_train], b[~b.is_train]
    T_pooled = float(train.groupby("batch").actual.max().median())
    per_batch, calib, sw_all = [], [], {}
    for pred in predictors:
        col = f"pred_{pred}"
        models = {k: R.fit_residual_model(train.actual.values, train[col].values, k,
                                          f"{name}: residuals of pred_{pred} on training rows "
                                          f"({DESC[k]}), "
                                          f"{len(train)} rows", upper=VALUE_CAP.get(name, np.inf))
                  for k in DESC}
        algs = [Dynkin(), BlindTrust(), FujiiYoshida(), FujiiYoshidaRefined(), Karisani.rosp()]
        sw_rows = []
        for bid, g in test.groupby("batch", sort=True):
            v, vh, t = g.actual.values, g[col].values, g.t.values
            inst = Instance(v, vh, name=f"{name}:{pred}")
            base = {"dataset": name, "predictor": pred, "batch": bid, "n": len(v), "eps": inst.eps,
                    "min_value": float(v.min()), "share_err_gt_0.63": float(np.mean(inst.errors > 0.63))}
            for a in algs:
                r = run(a, inst, t)
                per_batch.append({**base, "algorithm": a.name, "ratio": r.expected_value / inst.v_star,
                                  "p_best": float(r.hire_probs[inst.i_star]), "switched": int(r.switched)})
                if a.can_switch:
                    sw_rows.append(row_for_run(a, inst, t, run_id=f"real:{name}:{pred}:{a.name}:{bid}",
                                               dataset_or_generator=f"{name}:{pred}", batch_id=bid, seed=SEED))
            r = run(PooledThreshold(T_pooled), inst, t)
            per_batch.append({**base, "algorithm": "prophet_pooled_meeting4", "ratio": r.expected_value / inst.v_star,
                              "p_best": float(r.hire_probs[inst.i_star]), "switched": 0})
            for k, m in models.items():
                dinst = Instance(v, vh, m.dists(vh), m.source, name=inst.name)
                p = Prophet()
                r = run(p, dinst, t)
                per_batch.append({**base, "algorithm": f"prophet_{k}", "ratio": r.expected_value / inst.v_star,
                                  "p_best": float(r.hire_probs[inst.i_star]), "switched": 0})
                calib.append({"dataset": name, "predictor": pred, "model": k, "batch": bid,
                              "threshold": p.T, "realized_max": inst.v_star,
                              "max_below_threshold": int(inst.v_star < p.T), "dist_source": m.source})
        write_csv(sw_rows, os.path.join(SWITCH, f"real_{name}_{pred}.csv"))
        sw_all[pred] = sw_rows
    return per_batch, sw_all, calib, T_pooled


def semi_synthetic(name, b, rng):
    test = b[~b.is_train]
    rows = []
    algs = [BlindTrust(), FujiiYoshida(), FujiiYoshidaRefined(), Karisani.rosp(), Dynkin()]
    for s in SEMI_SIGMAS:
        for bid, g in test.groupby("batch", sort=True):
            v, t = g.actual.values, g.t.values
            vh = v * np.exp(s * rng.standard_normal(len(v)))
            inst = Instance(v, vh)
            for a in algs:
                r = run(a, inst, t)
                rows.append({"dataset": name, "sigma": s, "batch": bid, "eps": inst.eps, "algorithm": a.name,
                             "ratio": r.expected_value / inst.v_star, "switched": int(r.switched)})
    return rows


def hypothesis_table(sw_rows, b_test):
    """Near-zero hypothesis: where do triggers sit in their batch's value distribution, and are
    they under- or over-predicted?"""
    rows = [r for r in sw_rows if r["switched"] == 1 and r["algorithm"] == "karisani_rosp"]
    if not rows:
        return None
    q = []
    for r in rows:
        g = b_test[b_test.batch == r["batch_id"]].actual.values
        q.append(float(np.mean(g < r["trigger_value"])))
    q = np.array(q)
    over = np.mean([r["trigger_pred"] > r["trigger_value"] for r in rows])
    return {"switches": len(rows), "median trigger value percentile in batch": float(np.median(q)),
            "share of triggers in bottom 10% of batch": float(np.mean(q < 0.10)),
            "share of triggers in bottom 1% of batch": float(np.mean(q < 0.01)),
            "share of triggers over-predicted (pred > value)": float(over),
            "median trigger value": float(np.median([r["trigger_value"] for r in rows])),
            "median trigger error": float(np.median([r["trigger_error"] for r in rows]))}


def summarize(per_batch, calib, semi, sw, hyp, metrics, T_pooled):
    pb = pd.DataFrame(per_batch)
    lines = ["# Real data: predictor ladder, per-candidate prophet, switch analysis", "",
             "Average-case results on real batches (Meeting 4 batches, test period only). "
             "Ratios are per-batch E[value]/v*, averaged over batches with 95% CIs over batches. "
             "None of these are worst-case bounds.", ""]
    for ds, g in pb.groupby("dataset", sort=False):
        lines += [f"## {ds}", ""]
        if ds in metrics:
            lines += ["Predictor quality on test rows:", "", "| predictor | MAE of log1p(value) | median abs rel error | share with error > 0.63 |",
                      "|---|---|---|---|"]
            for k, m in metrics[ds].items():
                lines.append(f"| {k} | {m['test_mae_log']:.3f} | {m['test_median_abs_rel_err']:.3f} | {m['test_share_err_gt_0.63']:.3f} |")
            lines.append("")
        lines += [f"Test batches: {g.batch.nunique()}, n per batch: {int(g.n.iloc[0])}. "
                  f"Meeting 4 pooled prophet threshold: {T_pooled[ds]:.2f}.", "",
                  "| predictor | algorithm | mean ratio (95% CI) | P(best) | switch rate |", "|---|---|---|---|---|"]
        for (p, a), h in g.groupby(["predictor", "algorithm"], sort=False):
            m, lo, hi = ci(h.ratio)
            lines.append(f"| {p} | {a} | {m:.4f} [{lo:.4f}, {hi:.4f}] | {h.p_best.mean():.3f} | {h.switched.mean():.3f} |")
        lines.append("")
        cg = pd.DataFrame([c for c in calib if c["dataset"] == ds])
        lines += ["Prophet calibration (share of test batches whose realized max is below the threshold; "
                  "0.5 if the per-candidate distributions are calibrated for the batch max):", "",
                  "| predictor | distribution model | share max < threshold | median threshold |", "|---|---|---|---|"]
        for (p, mo), h in cg.groupby(["predictor", "model"], sort=False):
            lines.append(f"| {p} | {mo} | {h.max_below_threshold.mean():.3f} | {h.threshold.median():.2f} |")
        lines += ["", "Distribution sources:"] + [f"- {s}" for s in cg.dist_source.unique()] + [""]
        for p, rows in sw[ds].items():
            lines += [f"### Switch report: {ds}, predictor {p}", "", switch_report(rows), ""]
            if hyp[ds].get(p):
                lines += ["Near-zero-value hypothesis (Karisani ROSP switches only):", ""]
                lines += [f"- {k}: {v:.3f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in hyp[ds][p].items()]
                lines.append("")
    sd = pd.DataFrame(semi)
    lines += ["## Semi-synthetic predictor ladder (real values, prediction = value * exp(sigma Z))", "",
              "| dataset | sigma | algorithm | mean ratio (95% CI) | switch rate | median eps |", "|---|---|---|---|---|---|"]
    for (ds, s, a), h in sd.groupby(["dataset", "sigma", "algorithm"], sort=False):
        m, lo, hi = ci(h.ratio)
        lines.append(f"| {ds} | {s} | {a} | {m:.4f} [{lo:.4f}, {hi:.4f}] | {h.switched.mean():.3f} | {h.eps.median():.3f} |")
    return "\n".join(lines) + "\n"


def main(with_llm=True):
    t0 = time.time()
    try:
        import lightgbm  # noqa: F401
    except Exception as e:
        print("lightgbm unavailable, skipping LLM:", e)
        with_llm = False
    data = R.load_all(SEED, with_llm=with_llm)
    rng = np.random.default_rng(12345)
    per_batch, calib, semi, sw, hyp, T_pooled = [], [], [], {}, {}, {}
    metrics = {}
    sets = [("manifold", data["manifold"], data["manifold_predictors"])]
    if with_llm:
        sets.append(("llm", data["llm"], data["llm_predictors"]))
        metrics["llm"] = data["llm_metrics"]
    pm = data["manifold"]
    pmt = pm[~pm.is_train]
    metrics["manifold"] = {p: {"test_mae_log": float(np.mean(np.abs(np.log1p(pmt[f"pred_{p}"]) - np.log1p(pmt.actual)))),
                               "test_median_abs_rel_err": float(np.median(np.abs(1 - pmt[f"pred_{p}"] / pmt.actual))),
                               "test_share_err_gt_0.63": float(np.mean(np.abs(1 - pmt[f"pred_{p}"] / pmt.actual) > 0.63))}
                           for p in data["manifold_predictors"]}
    for name, b, preds in sets:
        pbr, swr, cal, T = evaluate_dataset(name, b, preds, rng)
        per_batch += pbr; calib += cal; sw[name] = swr; T_pooled[name] = T
        hyp[name] = {p: hypothesis_table(rows, b[~b.is_train]) for p, rows in swr.items()}
        semi += semi_synthetic(name, b, rng)
    pd.DataFrame(per_batch).to_csv(os.path.join(OUT, "per_batch.csv"), index=False)
    pd.DataFrame(calib).to_csv(os.path.join(OUT, "prophet_calibration.csv"), index=False)
    pd.DataFrame(semi).to_csv(os.path.join(OUT, "semi_synthetic.csv"), index=False)
    with open(os.path.join(OUT, "predictor_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(summarize(per_batch, calib, semi, sw, hyp, metrics, T_pooled))
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump({"seed": SEED, "semi_seed": 12345, "semi_sigmas": SEMI_SIGMAS, "with_llm": with_llm,
                   "batches": "reproduced from secretary_batches.py (same rng order)",
                   "runtime_s": time.time() - t0}, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(with_llm="--no-llm" not in sys.argv)
