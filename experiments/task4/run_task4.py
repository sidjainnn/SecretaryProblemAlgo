"""Task 4: instance-dependent guarantees. One command (about 10 minutes):

    .venv/bin/python experiments/task4/run_task4.py

Outputs in results/task4/:
  topk_table.csv        S_k(tau) = P(cutoff rule hires one of the top k), n -> infinity
  class_cutoff.csv      best single cutoff for the class C(k, delta) and its guarantee
  frontier.csv          optimal ORDINAL rule for C(k, delta) with worst-case floor (LP), n = 100, 500,
                        next to the best single cutoff with the same worst-case floor
  real_bounds.csv       per real batch: exact Dynkin ratio and the class bound it certifies
  real_ordinal.csv      ordinal class rule with (k, delta) chosen on HISTORY batches, test batches
  pareto.csv            heavy-tail limit L(alpha, tau) and the tail-adapted cutoff, with checks
  meta.json
Algorithm 1 by number of bad predictions: experiments/task4/alg1_by_m.py (separate).
"""
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import gammaln

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary import realdata as R                                                  # noqa: E402
from secretary.evaluate import cutoff_rank_probs                                     # noqa: E402
from secretary.instance_bounds import (batch_profile_bound, best_tau, class_bound, class_lp,  # noqa: E402
                                       pareto_best_tau, pareto_limit, topk_prob, topk_prob_inf)

OUT = os.path.join(ROOT, "results", "task4")
TAU_E = 1 / math.e
SEEDS = list(range(10))
KS = [1, 2, 3, 5, 9, 15, 25]
DELTAS = [0.0, 0.02, 0.05, 0.1, 0.2]
FLOORS = [0.0, 0.2, 0.25, 0.3, 0.35]


def full_rank_probs(p, n):
    """P(hire overall rank j), j = 1..n, from LP variables p[i, s] (s <= k)."""
    k = p.shape[1]
    i = np.arange(1, n + 1)[:, None]
    j = np.arange(1, n + 1)[None, :]
    out = np.zeros(n)
    for s in range(1, k + 1):
        ok = (j >= s) & (i >= s) & (i - s <= n - j)
        lg = (gammaln(j) - gammaln(s) - gammaln(j - s + 1)
              + gammaln(n - j + 1) - gammaln(i - s + 1) - gammaln(np.maximum(n - j - (i - s), 0) + 1)
              - (gammaln(n + 1) - gammaln(i + 1) - gammaln(n - i + 1)))
        M = np.where(ok, np.exp(np.where(ok, lg, 0.0)), 0.0)
        out += p[:, s - 1] @ M
    return out


def load_seed(seed):
    warnings.filterwarnings("ignore")
    d = R.load_all(seed=seed, with_llm=True)
    out = []
    for ds in ("markets", "llm"):
        b = d["manifold" if ds == "markets" else "llm"]
        for (bt, tr), g in b.groupby(["batch", "is_train"], sort=True):
            out.append((ds, seed, bt, "history" if tr else "test", np.sort(g.actual.values.astype(float))[::-1]))
    return out


def part_tables():
    taus = [TAU_E, 0.33, 0.2, 0.12, 0.07]
    rows = [dict(tau=t, k=k, S_k=topk_prob_inf(t, k)) for t in taus for k in (1, 2, 3, 5, 10, 25, 100)]
    rows += [dict(tau=t, k="inf", S_k=1 - t) for t in taus]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "topk_table.csv"), index=False)
    cc = []
    for k in KS:
        for d in DELTAS:
            t, b = best_tau(k, d)
            cc.append(dict(k=k, delta=d, best_tau=t, guarantee_on_class=b, worst_case=t * math.log(1 / t),
                           at_1e=class_bound(TAU_E, k, d)))
    pd.DataFrame(cc).to_csv(os.path.join(OUT, "class_cutoff.csv"), index=False)


def single_cutoff_with_floor(k, d, n, floor):
    """Best single cutoff for C(k, d) subject to P(hire best) = S_1(n, tau) >= floor."""
    grid = np.linspace(0.005, 0.995, 991)
    best = (np.nan, -1.0)
    for t in grid:
        if topk_prob(n, t, 1) >= floor:
            v = class_bound(t, k, d, n)
            if v > best[1]:
                best = (t, v)
    return best


def part_frontier():
    rows = []
    for n in (100, 500):
        for k in (2, 3, 5, 9):
            for d in (0.0, 0.05, 0.1):
                for fl in FLOORS:
                    r = class_lp(n, k, d, fl)
                    t, sc = single_cutoff_with_floor(k, d, n, fl)
                    rows.append(dict(n=n, k=k, delta=d, floor=fl, lp_class_guarantee=r["value"],
                                     lp_worst_case=r.get("worst_case", np.nan), cutoff_tau=t,
                                     cutoff_class_guarantee=sc))
                    print("frontier", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "frontier.csv"), index=False)


def part_real(batches):
    rows = []
    for ds, seed, bt, split, s in batches:
        if split != "test":
            continue
        b = batch_profile_bound(s, TAU_E)
        k90 = int(np.sum(s >= 0.9 * s[0]))
        rows.append(dict(dataset=ds, seed=seed, batch=bt, n=len(s), exact=b["exact"], profile_bound=b["bound"],
                         profile_k=b["k"], profile_delta=b["delta"], k90=k90,
                         bound_delta10=class_bound(TAU_E, k90, 0.1, len(s))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "real_bounds.csv"), index=False)
    return df


def part_ordinal(batches):
    """Choose (k, delta) on history batches for each worst-case floor; score on test batches."""
    by = {}
    for ds, seed, bt, split, s in batches:
        by.setdefault((ds, split), []).append((seed, bt, s))
    rows, choice = [], []
    for ds in ("markets", "llm"):
        n = len(by[(ds, "test")][0][2])
        hist = by[(ds, "history")]
        hist = [h for h in hist if len(h[2]) == n]
        for fl in FLOORS:
            best = None
            for k in KS:
                for d in DELTAS:
                    r = class_lp(n, k, d, fl)
                    if not np.isfinite(r["value"]):
                        continue
                    P = full_rank_probs(r["p"], n)
                    h = float(np.mean([P @ s / s[0] for _, _, s in hist]))
                    if best is None or h > best[0]:
                        best = (h, k, d, P, r)
            h, k, d, P, r = best
            choice.append(dict(dataset=ds, floor=fl, k=k, delta=d, history_ratio=h, worst_case=r["worst_case"],
                               class_guarantee=r["value"]))
            for seed, bt, s in by[(ds, "test")]:
                rows.append(dict(dataset=ds, floor=fl, seed=seed, batch=bt, k=k, delta=d,
                                 value=float(P @ s), vmax=s[0], p_best=float(P[0]), worst_case=r["worst_case"]))
            print("ordinal", choice[-1], flush=True)
        # single cutoff chosen on history under the same floors (reference)
        for fl in FLOORS:
            taus = [t for t in np.linspace(0.01, 0.6, 60) if topk_prob(n, t, 1) >= fl]
            Ps = {t: cutoff_rank_probs(n, t) for t in taus}
            t = max(taus, key=lambda t: np.mean([Ps[t] @ s / s[0] for _, _, s in hist]))
            for seed, bt, s in by[(ds, "test")]:
                rows.append(dict(dataset=ds, floor=fl, seed=seed, batch=bt, k=np.nan, delta=np.nan, tau=t,
                                 value=float(Ps[t] @ s), vmax=s[0], p_best=float(Ps[t][0]),
                                 worst_case=topk_prob(n, t, 1), rule="cutoff"))
    df = pd.DataFrame(rows)
    df["rule"] = df["rule"].fillna("ordinal")
    df.to_csv(os.path.join(OUT, "real_ordinal.csv.gz"), index=False)
    pd.DataFrame(choice).to_csv(os.path.join(OUT, "ordinal_choice.csv"), index=False)
    return df


def part_pareto():
    from scipy import stats
    rng = np.random.default_rng(11)
    rows = []
    for a in (1.1, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0):
        L = pareto_limit(a)
        t, Lt = pareto_best_tau(a)
        mc = {}
        for n in (500, 5000):
            P = cutoff_rank_probs(n, TAU_E)
            r = [P @ (s := np.sort(stats.pareto.rvs(a, size=n, random_state=rng))[::-1]) / s[0] for _ in range(800)]
            mc[n] = (float(np.mean(r)), float(np.std(r, ddof=1) / np.sqrt(len(r))))
        rows.append(dict(alpha=a, limit_at_1e=L, best_tau=t, limit_at_best_tau=Lt, worst_case_at_best_tau=t * math.log(1 / t),
                         mc_n500=mc[500][0], mc_n500_se=mc[500][1], mc_n5000=mc[5000][0], mc_n5000_se=mc[5000][1]))
        print("pareto", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pareto.csv"), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    part_tables()
    part_pareto()
    part_frontier()
    with ProcessPoolExecutor(max_workers=6) as ex:
        batches = [b for bs in ex.map(load_seed, SEEDS) for b in bs]
    rb = part_real(batches)
    print(rb.groupby("dataset")[["exact", "profile_bound", "bound_delta10", "profile_k", "k90"]].mean().round(4))
    od = part_ordinal(batches)
    print(od.groupby(["dataset", "rule", "floor"]).apply(lambda g: g.value.sum() / g.vmax.sum()).round(4))
    json.dump({"seeds": SEEDS, "ks": KS, "deltas": DELTAS, "floors": FLOORS, "pareto_mc_seed": 11,
               "runtime_s": time.time() - t0}, open(os.path.join(OUT, "meta.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
