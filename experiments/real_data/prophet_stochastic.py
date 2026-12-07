"""Stochastic benchmark on real-data prediction models (mentor item 1).

For each dataset, predictor and per-candidate distribution model fitted on TRAINING rows:
take test batches' predictions as given, redraw every candidate's value independently from its
own distribution (value = pred x ratio, or pred + residual, from the training residuals), draw
uniform random arrival times, and run every algorithm. The learning-augmented algorithms see the
same point predictions that define the distributions, so prophet and they share one prediction
model.

Reported: E[ALG] / E[max], labeled "stochastic benchmark, E[ALG]/E[max]". This is NOT a
worst-case competitive ratio and is never plotted with one. E[max] is estimated from N_EMAX
independent draws per batch. CIs are over batches (batch means are independent draws of the
batch-level estimate).

Output: results/real_data/prophet_stochastic.csv, prophet_stochastic.md
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from secretary import realdata as R
from secretary.algorithms import BlindTrust, Dynkin, FujiiYoshida, FujiiYoshidaRefined, Karisani, Prophet
from secretary.core import Instance, run

sys.path.insert(0, os.path.dirname(__file__))
from run_all import DESC, VALUE_CAP, Z95  # noqa: E402

OUT = os.path.join(ROOT, "results", "real_data")
SEED = 0
N_BATCHES = 12          # test batches per (dataset, predictor), chosen with a fixed seed
N_DRAWS = {"manifold": 300, "llm": 80}
N_EMAX = 20000


def sampler_for(dists):
    """Vectorized sampler equivalent in law to [d.rvs() for d in dists] (+ tie-breaking jitter)."""
    groups = {}
    for i, d in enumerate(dists):
        arr = d.r if hasattr(d, "r") else d.e
        groups.setdefault(id(arr), (arr, []))[1].append(i)
    preds = np.array([d.pred for d in dists])
    additive = not hasattr(dists[0], "r")
    upper = dists[0].upper
    groups = [(arr, np.array(ix)) for arr, ix in groups.values()]

    def draw(rng, size=None):
        shape = (len(dists),) if size is None else (size, len(dists))
        out = np.empty(shape)
        for arr, ix in groups:
            k = rng.integers(len(arr), size=shape[:-1] + (len(ix),))
            out[..., ix] = arr[k]
        v = preds + out if additive else preds * out
        v = np.clip(v, 1e-9, upper)
        return v + 1e-6 * rng.random(shape)
    return draw


def main():
    t0 = time.time()
    data = R.load_all(SEED, with_llm=True)
    rng = np.random.default_rng(777)
    rows = []
    for name, preds in (("manifold", data["manifold_predictors"]), ("llm", data["llm_predictors"])):
        b = data[name]
        train, test = b[b.is_train], b[~b.is_train]
        bids = np.sort(rng.choice(test.batch.unique(), size=N_BATCHES, replace=False))
        for pred in preds:
            col = f"pred_{pred}"
            for kind in DESC:
                m = R.fit_residual_model(train.actual.values, train[col].values, kind,
                                         f"{name}: residuals of pred_{pred} on training rows ({DESC[kind]}), "
                                         f"{len(train)} rows", upper=VALUE_CAP.get(name, np.inf))
                for bid in bids:
                    vh = test[test.batch == bid][col].values
                    dists = m.dists(vh)
                    draw = sampler_for(dists)
                    emax_draws = draw(rng, N_EMAX).max(axis=1)
                    emax = float(emax_draws.mean())
                    algs = [Prophet(), Dynkin(), BlindTrust(), FujiiYoshida(), FujiiYoshidaRefined(), Karisani.rosp()]
                    acc = {a.name: [] for a in algs}
                    sw = {a.name: [] for a in algs}
                    for _ in range(N_DRAWS[name]):
                        v = draw(rng)
                        inst = Instance(v, vh, dists, m.source, name=f"{name}:{pred}:{kind}")
                        t = rng.random(len(v))
                        for a in algs:
                            r = run(a, inst, t)
                            acc[a.name].append(r.expected_value)
                            sw[a.name].append(r.switched)
                    for a in algs:
                        rows.append({"dataset": name, "predictor": pred, "dist_model": kind, "batch": bid,
                                     "algorithm": a.name, "e_alg": float(np.mean(acc[a.name])),
                                     "e_max": emax, "e_max_se": float(emax_draws.std(ddof=1) / np.sqrt(N_EMAX)),
                                     "ratio_to_emax": float(np.mean(acc[a.name])) / emax,
                                     "switch_rate": float(np.mean(sw[a.name])), "n_draws": N_DRAWS[name],
                                     "dist_source": m.source})
                print(name, pred, kind, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "prophet_stochastic.csv"), index=False)
    lines = ["# Stochastic benchmark on real-data prediction models, E[ALG]/E[max]", "",
             "Not a worst-case competitive ratio. Values are redrawn independently from per-candidate",
             "distributions fitted on training residuals; predictions are the real test-batch predictions;",
             f"arrival times are uniform. {N_BATCHES} test batches per dataset (fixed seed 777), "
             f"{N_DRAWS} draws per batch, E[max] from {N_EMAX} draws. CIs are over batches.", "",
             "| dataset | predictor | distribution model | algorithm | E[ALG]/E[max] (95% CI) | switch rate |",
             "|---|---|---|---|---|---|"]
    for (d, p, k, a), g in df.groupby(["dataset", "predictor", "dist_model", "algorithm"], sort=False):
        x = g.ratio_to_emax.values
        h = Z95 * x.std(ddof=1) / np.sqrt(len(x))
        lines.append(f"| {d} | {p} | {k} | {a} | {x.mean():.4f} [{x.mean() - h:.4f}, {x.mean() + h:.4f}] "
                     f"| {g.switch_rate.mean():.3f} |")
    lines += ["", "Distribution sources:"] + [f"- {s}" for s in df.dist_source.unique()]
    with open(os.path.join(OUT, "prophet_stochastic.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
