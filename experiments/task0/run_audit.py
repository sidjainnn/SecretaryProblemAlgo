"""Task 0: audit of the Meeting 4 real-data numbers. One command:

    .venv/bin/python experiments/task0/run_audit.py

Needs results/task0/slides_by_seed.csv from reproduce_slides.py (seeds 0..20 of the original
script). Writes to results/task0/:
  official_seeds0_9.csv     original script, seeds 0..9: mean and 95% t-interval over seeds
  batches.csv               fixed Meeting 4 batches (data seed 0), one row per test batch and
                            algorithm: realized (order as in the data) and expected over random
                            arrival orders (exact where possible, 1,000 orders for Algorithm 1)
  fixed_batch_summary.csv   three metrics for both, plus arrival-order noise (sd of the
                            ratio of sums when every batch gets one random order)
  batch_stats.csv           batch sizes, dropped data, ties
  meta.json                 seeds, data hashes, runtime
The frozen batches (values, predictions, times) go to data/frozen/ (gitignored); their SHA-256
is in meta.json so anyone can confirm identical batches.
"""
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary import realdata as R                                    # noqa: E402
from secretary.algorithms import Karisani                              # noqa: E402
from secretary.core import Instance, run                               # noqa: E402
from secretary.evaluate import cutoff_expected, threshold_expected     # noqa: E402
from secretary.stats import seed_interval                              # noqa: E402

OUT = os.path.join(ROOT, "results", "task0")
FROZEN = os.path.join(ROOT, "data", "frozen")
DATA_SEED = 0          # the Meeting 4 batches
ORDER_SEED = 2026      # random arrival orders for the expectation
N_ORDERS = 1000
TAU_D = 1 / np.e
PRED = {"markets": "pred_provided", "llm": "pred_lgbm"}
SLIDE = {("markets", "dynkin"): .63, ("markets", "prophet"): .47, ("markets", "blind"): .73,
         ("markets", "alg1"): .66, ("llm", "dynkin"): .64, ("llm", "prophet"): .47,
         ("llm", "blind"): .24, ("llm", "alg1"): .67}


def dynkin_realized(v, t, tau=TAU_D):
    seen = -np.inf
    for i in np.argsort(t):
        if t[i] > tau and v[i] > seen:
            return i
        seen = max(seen, v[i])
    return -1


def dynkin_orders(v, n_orders, rng, tau=TAU_D):
    """Value hired by the cutoff rule for n_orders random arrival orders (vectorized)."""
    n = len(v)
    T = rng.random((n_orders, n))
    order = np.argsort(T, axis=1)
    vs = v[order]
    ts = np.take_along_axis(T, order, axis=1)
    pre_max = np.maximum.accumulate(np.where(ts <= tau, vs, -np.inf), axis=1)[:, -1]
    run_max = np.maximum.accumulate(vs, axis=1)
    prev_max = np.concatenate([np.full((n_orders, 1), -np.inf), run_max[:, :-1]], axis=1)
    ok = (ts > tau) & (vs > prev_max)
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), -1)
    out = np.where(first >= 0, vs[np.arange(n_orders), np.maximum(first, 0)], 0.0)
    return out


def frozen_hash(df, name):
    os.makedirs(FROZEN, exist_ok=True)
    buf = df.to_csv(index=False, float_format="%.10g").encode()
    path = os.path.join(FROZEN, f"{name}_dataseed{DATA_SEED}.csv")
    open(path, "wb").write(buf)
    return hashlib.sha256(buf).hexdigest(), path


def audit_dataset(name, b, raw_info):
    pcol = PRED[name]
    train, test = b[b.is_train], b[~b.is_train]
    T = float(train.groupby("batch").actual.max().median())           # pooled prophet threshold
    alg1 = Karisani.rosp()
    rng = np.random.default_rng(ORDER_SEED)
    rows, noise_d, noise_a = [], [], []
    for bt, g in test.groupby("batch", sort=True):
        v, vh, t = g.actual.values, g[pcol].values, g.t.values
        vmax, ib = v.max(), int(np.argmax(v))
        ih = int(np.argmax(vh))
        inst = Instance(v, vh)
        # realized, order as in the data
        d = dynkin_realized(v, t)
        r1 = run(alg1, inst, t)
        p_i = next((i for i in np.argsort(t) if v[i] >= T), -1)
        real = {"dynkin": (0.0 if d < 0 else v[d], float(d == ib)),
                "alg1": (r1.expected_value, float(r1.hire_probs[ib])),
                "blind": (v[ih], float(ih == ib)),
                "prophet": (0.0 if p_i < 0 else v[p_i], float(p_i == ib))}
        # expected over random arrival orders
        cd = cutoff_expected(v, TAU_D)
        cp = threshold_expected(v, T)
        a_vals, a_best = np.empty(N_ORDERS), np.empty(N_ORDERS)
        for k in range(N_ORDERS):
            rr = run(alg1, inst, rng.random(len(v)))
            a_vals[k], a_best[k] = rr.expected_value, rr.hire_probs[ib]
        noise_a.append(a_vals)
        noise_d.append(dynkin_orders(v, N_ORDERS, rng))
        exp = {"dynkin": (cd["value"], cd["p_best"], "exact"),
               "alg1": (a_vals.mean(), a_best.mean(), f"monte_carlo_{N_ORDERS}"),
               "blind": (v[ih], float(ih == ib), "exact"),
               "prophet": (cp["value"], cp["p_best"], "exact")}
        near = lambda f: int((v >= f * vmax).sum())
        for a in real:
            rows.append({"dataset": name, "batch": bt, "n": len(v), "vmax": vmax, "algorithm": a,
                         "real_value": real[a][0], "real_p_best": real[a][1],
                         "exp_value": exp[a][0], "exp_p_best": exp[a][1], "exp_method": exp[a][2],
                         "within90": near(0.9), "within95": near(0.95),
                         "ties_at_max": int((np.abs(v - vmax) < 2e-6).sum()), "prophet_T": T})
    df = pd.DataFrame(rows)
    # arrival-order noise: ratio of sums when every batch gets one random order (replicate k)
    vm = df[df.algorithm == "dynkin"].vmax.values
    rs_d = np.array(noise_d).sum(axis=0) / vm.sum()
    rs_a = np.array(noise_a).sum(axis=0) / vm.sum()
    return df, {"dynkin": rs_d, "alg1": rs_a}, T


def summarize(df, noise):
    out = []
    for (ds, a), g in df.groupby(["dataset", "algorithm"]):
        for kind in ("real", "exp"):
            out.append({"dataset": ds, "algorithm": a, "order": "as in data" if kind == "real" else "expected over random orders",
                        "ratio_of_sums": g[f"{kind}_value"].sum() / g.vmax.sum(),
                        "mean_batch_ratio": (g[f"{kind}_value"] / g.vmax).mean(),
                        "p_best": g[f"{kind}_p_best"].mean(),
                        "zero_hire_share": float((g[f"{kind}_value"] == 0).mean()) if kind == "real" else np.nan,
                        "order_noise_sd": float(noise[ds][a].std()) if (kind == "exp" and a in noise[ds]) else np.nan})
    return pd.DataFrame(out)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    # A. official numbers from the original script, seeds 0..9
    s = pd.read_csv(os.path.join(OUT, "slides_by_seed.csv"))
    s = s[s.seed.between(0, 9)]
    off = []
    for (ds, a), g in s.groupby(["dataset", "algorithm"]):
        row = {"dataset": ds, "algorithm": a, "seeds": " ".join(map(str, sorted(g.seed))),
               "slide": SLIDE.get((ds, a))}
        for m in ("ratio_of_sums", "mean_batch_ratio", "p_best", "zero_hire_share"):
            si = seed_interval(g[m])
            row.update({m: si["mean"], f"{m}_lo": si["lo"], f"{m}_hi": si["hi"], f"{m}_sd": si["sd"]})
        off.append(row)
    pd.DataFrame(off).to_csv(os.path.join(OUT, "official_seeds0_9.csv"), index=False)

    # B. fixed Meeting 4 batches
    data = R.load_all(seed=DATA_SEED, with_llm=True)
    pm, llm, raw = data["manifold"], data["llm"], data["llm_raw"]
    meta = {"data_seed": DATA_SEED, "order_seed": ORDER_SEED, "n_orders": N_ORDERS,
            "official_seeds": list(range(10)), "predictors": PRED}
    h, p = frozen_hash(pm[["batch", "is_train", "t", "actual", "pred_provided"]], "manifold_batches")
    meta["manifold_batches_sha256"], meta["manifold_batches_file"] = h, os.path.relpath(p, ROOT)
    h, p = frozen_hash(llm[["batch", "is_train", "t", "ContextTokens", "actual", "pred_lgbm"]], "llm_batches")
    meta["llm_batches_sha256"], meta["llm_batches_file"] = h, os.path.relpath(p, ROOT)

    hours = raw.groupby("hour").size()
    test_hours = raw[~raw.is_train].groupby("hour").size()
    cohorts = pm.groupby("cohort").batch.nunique()
    stats = {"llm_hours_total": int(len(hours)), "llm_hours_kept": int((hours >= R.LLM_PER_HOUR).sum()),
             "llm_hours_dropped_lt500": int((hours < R.LLM_PER_HOUR).sum()),
             "llm_test_hours_total": int(len(test_hours)),
             "llm_test_hours_kept": int((test_hours >= R.LLM_PER_HOUR).sum()),
             "llm_sampled_per_hour_min_median_max": [int(hours.min()), int(hours.median()), int(hours.max())],
             "manifold_batches_per_cohort": {k: int(v) for k, v in cohorts.items()}}

    dfs, noise, Ts = [], {}, {}
    for name, b in (("markets", pm), ("llm", llm)):
        df, nz, T = audit_dataset(name, b, stats)
        dfs.append(df); noise[name] = nz; Ts[name] = T
    df = pd.concat(dfs)
    df.to_csv(os.path.join(OUT, "batches.csv"), index=False)
    summ = summarize(df, noise)
    summ.to_csv(os.path.join(OUT, "fixed_batch_summary.csv"), index=False)
    bs = (df[df.algorithm == "dynkin"].groupby("dataset")
          .agg(batches=("batch", "count"), n=("n", "first"), within90_mean=("within90", "mean"),
               within95_mean=("within95", "mean"), batches_with_tied_max=("ties_at_max", lambda x: int((x > 1).sum())))
          .reset_index())
    bs.to_csv(os.path.join(OUT, "batch_stats.csv"), index=False)
    meta.update({"batch_stats": stats, "prophet_T": Ts, "runtime_s": time.time() - t0})
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=2, default=str)
    print(pd.DataFrame(off)[["dataset", "algorithm", "slide", "ratio_of_sums", "ratio_of_sums_lo", "ratio_of_sums_hi",
                             "mean_batch_ratio", "p_best"]].round(3).to_string())
    print(summ.round(3).to_string())
    print(bs.to_string())
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
