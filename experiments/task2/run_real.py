"""Task 2: prophet rules on real data. One command:

    .venv/bin/python experiments/task2/run_real.py               # data seeds 0..9
    .venv/bin/python experiments/task2/run_real.py --seeds 0     # quick

Per-candidate distributions (the "prediction-based prior"): value = prediction x residual ratio,
residual ratios from the TRAINING rows of the same predictor, binned by prediction decile
(secretary.realdata.fit_residual_model, kind residual_binned); Manifold values truncated at the
known cap of 100. Predictors: provided (Manifold), LightGBM (LLM). Only training/history rows are
used to fit anything.

Two evaluations, reported separately:
  A. Real values (results/task2/real_by_batch.csv, real_summary.csv): the true batch values, each
     batch scored as the expectation over random arrival orders (single-threshold rules exactly;
     the rest with ORDERS common random orders), plus the order as in the data. Three metrics:
     ratio of sums, mean per-batch ratio, best-hire probability. This is an average over real
     batches, NOT E[ALG]/E[max] under the model and NOT a worst-case ratio.
  B. Stochastic benchmark, E[ALG]/E[max] (results/task2/stochastic.csv), data seed 0 only: values
     redrawn from the fitted per-candidate distributions (the world in which the prophet
     guarantees apply), 12 test batches per dataset.
Algorithms: Samuel-Cahn median, E[max]/2, single 1/e-quantile threshold (Ehsani et al.),
Esfandiari et al. step thresholds, robust prophet (capped), predicted-prior MaxProb with beta = 0
and 1/3 (prior = empirical distribution of all history values, ignoring predictions), and
Dynkin and Algorithm 1 for reference.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "real_data"))
from secretary import realdata as R                                                  # noqa: E402
from secretary.algorithms import (HalfEmax, Karisani, PredictedPriorMaxProb, Prophet,  # noqa: E402
                                  ProphetSecretaryEHLM, ProphetSecretarySingle, RobustProphet)
from secretary.core import Instance, run                                             # noqa: E402
from secretary.algorithms.prophet_variants import _CachedThreshold                   # noqa: E402
from secretary.evaluate import cutoff_expected, threshold_expected                   # noqa: E402

OUT = os.path.join(ROOT, "results", "task2")
_TAG = ""
PRED = {"markets": "pred_provided", "llm": "pred_lgbm"}
CAP = {"markets": 100 + 1e-5, "llm": np.inf}
ORDER_SEED = 4242
KIND = "residual_binned"


class EmpiricalCDF:
    def __init__(self, values, source):
        self.x = np.sort(np.asarray(values, float))
        self.source = source

    def cdf(self, v):
        return np.searchsorted(self.x, v, side="right") / len(self.x)


def threshold_rules():
    return [Prophet(), HalfEmax(), ProphetSecretarySingle()]


def mc_rules(prior, theta=0.63):
    return [ProphetSecretaryEHLM(), RobustProphet(theta=theta, cap=True),
            PredictedPriorMaxProb(0.0, prior=prior, name="predicted_prior_beta0"),
            PredictedPriorMaxProb(1 / 3, prior=prior, name="predicted_prior_beta1/3"),
            Karisani.rosp()]


def set_emax(dists, rng, draws=50_000):
    """E[max] of the per-candidate distributions by Monte Carlo (vectorized sampler), shared with
    the E[max]-based rules. Relative standard error is printed into the row."""
    from prophet_stochastic import sampler_for
    m = sampler_for(dists)(rng, draws).max(axis=1)
    _CachedThreshold.emax_hint = {id(dists): float(m.mean())}
    return float(m.mean()), float(m.std(ddof=1) / np.sqrt(draws))


def evaluate_batch(v, vh, t, dists, prior, src, orders, rng):
    emax, emax_se = set_emax(dists, rng)
    inst = Instance(v, vh, dists, src)
    ib, vmax = int(np.argmax(v)), v.max()
    rows = []
    d = cutoff_expected(v, 1 / math.e)
    rows.append(("dynkin", d["value"], d["p_best"], None, None, np.nan))
    for a in threshold_rules():
        a.reset(vh, dists)
        e = threshold_expected(v, a.T)
        rr = run(a, inst, t)
        rows.append((a.name, e["value"], e["p_best"], rr.expected_value, rr.hire_probs[ib], a.T))
    times = rng.random((orders, len(v)))
    for a in mc_rules(prior):
        vals = np.empty(orders)
        pb = np.empty(orders)
        for k in range(orders):
            r = run(a, inst, times[k])
            vals[k], pb[k] = r.expected_value, r.hire_probs[ib]
        rr = run(a, inst, t)
        rows.append((a.name, vals.mean(), pb.mean(), rr.expected_value, rr.hire_probs[ib], getattr(a, "T", np.nan)))
    return [dict(algorithm=a, value=x, p_best=p, real_value=rv, real_p_best=rp, threshold=T, vmax=vmax,
                 model_emax=emax, model_emax_se=emax_se)
            for a, x, p, rv, rp, T in rows]


def stochastic_rows(ds, test, m, pcol, prior, rng, n_batches=12, draws=150):
    from prophet_stochastic import sampler_for
    out = []
    bids = np.sort(rng.choice(test.batch.unique(), size=n_batches, replace=False))
    for bid in bids:
        vh = test[test.batch == bid][pcol].values
        dists = m.dists(vh)
        draw = sampler_for(dists)
        emax, _ = set_emax(dists, rng)
        algs = threshold_rules() + mc_rules(prior)
        acc = {a.name: [] for a in algs}
        for _ in range(draws):
            v = draw(rng)
            inst = Instance(v, vh, dists, m.source)
            t = rng.random(len(v))
            for a in algs:
                acc[a.name].append(run(a, inst, t).expected_value)
        for a in algs:
            out.append(dict(dataset=ds, batch=bid, algorithm=a.name, e_alg=float(np.mean(acc[a.name])), e_max=emax,
                            ratio_to_emax=float(np.mean(acc[a.name])) / emax, draws=draws, dist_source=m.source))
    return out


def run_seed(seed, orders, with_stochastic, cap_mode="condition"):
    import warnings
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rows, stoch, sources = [], [], {}
    data = R.load_all(seed=seed, with_llm=True)
    rng = np.random.default_rng(ORDER_SEED + seed)
    for ds, b in (("markets", data["manifold"]), ("llm", data["llm"])):
        pcol = PRED[ds]
        train, test = b[b.is_train], b[~b.is_train]
        cap = CAP[ds] if ds == "markets" else float(train.actual.max())   # LLM: history maximum
        src = (f"{ds}, data seed {seed}: value = {pcol} x residual ratio from {len(train)} training rows "
               f"({KIND}, 10 prediction deciles); cap {cap:g} "
               f"({'known score cap' if ds == 'markets' else 'largest history value'})")
        m = R.fit_residual_model(train.actual.values, train[pcol].values, KIND, src, upper=cap, cap_mode=cap_mode)
        prior = EmpiricalCDF(train.actual.values, f"{ds}, data seed {seed}: empirical distribution of all "
                                                   f"{len(train)} history values (one prior for every candidate)")
        sources[f"{ds}/seed{seed}"] = {"per_candidate": m.source, "predicted_prior": prior.source}
        for bt, g in test.groupby("batch", sort=True):
            v, vh, t = g.actual.values, g[pcol].values, g.t.values
            for r in evaluate_batch(v, vh, t, m.dists(vh), prior, m.source, orders, rng):
                r.update(seed=seed, dataset=ds, batch=bt, n=len(v))
                rows.append(r)
        if with_stochastic:
            stoch += stochastic_rows(ds, test, m, pcol, prior, np.random.default_rng(777))
    print(f"seed {seed} done, {time.time() - t0:.0f}s", flush=True)
    return rows, stoch, sources


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--orders", type=int, default=200)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--cap-mode", default="condition", choices=["condition", "clip"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global OUT
    if a.tag:
        OUT = os.path.join(OUT, a.tag)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    rows, stoch, sources = [], [], {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_seed, s, a.orders, s == a.seeds[0], a.cap_mode) for s in a.seeds]
        for f in futs:
            r, st_, so = f.result()
            rows += r; stoch += st_; sources.update(so)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "real_by_batch.csv.gz"), index=False)
    df = pd.DataFrame(rows)
    summ = []
    for (ds, alg), g in df.groupby(["dataset", "algorithm"]):
        for kind, lab in (("", "random (expected)"), ("real_", "as in data")):
            if g[f"{kind}value"].isna().all():
                continue
            per = g.groupby("seed").apply(lambda x: pd.Series({
                "ratio_of_sums": x[f"{kind}value"].sum() / x.vmax.sum(),
                "mean_batch_ratio": (x[f"{kind}value"] / x.vmax).mean(),
                "p_best": x[f"{kind}p_best"].mean(),
                "zero_share": float((x[f"{kind}value"] == 0).mean())}))
            sd = per.std() if len(per) > 1 else per.mean() * np.nan
            summ.append(dict(dataset=ds, algorithm=alg, order=lab, seeds=len(per),
                             **{k: v for k, v in per.mean().items()},
                             **{f"{k}_ci_half": 2.262 * v / np.sqrt(len(per)) if len(per) == 10 else
                                (1.96 * v / np.sqrt(len(per)) if len(per) > 1 else np.nan) for k, v in sd.items()}))
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "real_summary.csv"), index=False)
    st = pd.DataFrame(stoch)
    st.to_csv(os.path.join(OUT, "stochastic.csv"), index=False)
    json.dump({"seeds": a.seeds, "orders": a.orders, "order_seed": ORDER_SEED, "dist_kind": KIND, "cap_mode": a.cap_mode,
               "sources": sources, "runtime_s": time.time() - t0}, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    print(pd.DataFrame(summ).round(4).to_string())
    print(st.groupby(["dataset", "algorithm"]).ratio_to_emax.agg(["mean", "std", "count"]).round(4).to_string())


if __name__ == "__main__":
    main()
