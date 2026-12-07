"""Empirical worst ratio vs eps for every learning-augmented plug-in.

For each eps on a grid, each algorithm is evaluated on every deterministic generator family
(plus threshold_window instances near each algorithm's theta):
  - n = 6 with the exact evaluator,
  - n = 30 with Monte Carlo (95% CI).
The plotted value is the minimum estimate over these generated instances: an EMPIRICAL WORST
over the families tried, not the competitive ratio (which is a min over all instances).
Output: results/sim/ratio_vs_eps.csv (one row per algorithm x instance) and ratio_vs_eps.png.
"""
import csv
import json
import math
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import SIM, write_meta
from secretary import generators as g
from secretary.algorithms import learning_augmented
from secretary.bounds import claimed_bound
from secretary.evaluate import exact, monte_carlo

SEED = 7
REPS = 3
MC_SAMPLES = 2000
EPS = [round(x, 2) for x in np.arange(0.0, 1.0, 0.05)] + [0.58, 0.63, 0.646, 0.99, 1.25, 1.5, 2.0]
EPS = sorted(set(EPS))
NEEDS_ERR_BELOW_1 = {"hard_underpredicted_best", "fy_adversarial"}

algs = learning_augmented()
rng = np.random.default_rng(SEED)
rows = []
t_start = time.time()


def record(alg, inst, n, gen, seed_used, est):
    rows.append({"algorithm": alg.name, "params": json.dumps(alg.params(), sort_keys=True), "n": n,
                 "eps": inst.eps, "generator": gen, "instance": inst.name, "seed": seed_used,
                 "method": est.method, "estimate": est.mean, "ci_lo": est.lo, "ci_hi": est.hi,
                 "n_samples": est.n_samples, "runtime_s": est.runtime_s,
                 "claimed_bound": claimed_bound(alg, inst)})


for e in EPS:
    for name, f in g.DETERMINISTIC.items():
        if e >= 1 and name in NEEDS_ERR_BELOW_1:
            continue
        for rep in range(REPS):
            for n in (6, 30):
                inst = f(n, e, rng)
                for k, alg in enumerate(algs):
                    s = SEED * 100000 + len(rows)
                    est = exact(alg, inst) if n <= 7 else monte_carlo(alg, inst, MC_SAMPLES, s)
                    record(alg, inst, n, name, s, est)
for alg in algs:
    if alg.theta is None:
        continue
    for off in (1e-4, 1e-3, 5e-3):
        for kind in ("hard", "random"):
            for n in (6, 30):
                inst = g.threshold_window(n, off, rng, alg.theta, kind)
                s = SEED * 100000 + len(rows)
                est = exact(alg, inst) if n <= 7 else monte_carlo(alg, inst, MC_SAMPLES, s)
                record(alg, inst, n, "threshold_window", s, est)

with open(os.path.join(SIM, "ratio_vs_eps.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------------ plot
colors = {"dynkin": "tab:gray", "blind_trust": "tab:orange", "fujii_yoshida": "tab:blue",
          "fujii_yoshida_refined": "tab:cyan", "karisani_rosp": "tab:green", "karisani_cosp": "tab:red"}
fig, ax = plt.subplots(figsize=(9, 5.6))
xs = np.linspace(0, 2.0, 400)
ax.plot(xs, (1 - xs) / (1 + xs), color="k", lw=1.2, label="(1-eps)/(1+eps)")
for c, lab, ls, va in [(0.215, "0.215 (FY)", ":", "top"), (0.221, "0.221 (Karisani ROSP)", "--", "bottom"),
                       (0.262, "0.262 (Karisani COSP)", "-.", "center"), (1 / math.e, "1/e", (0, (5, 1)), "center")]:
    ax.axhline(c, color="0.35", ls=ls, lw=0.9)
    ax.text(2.0, c, " " + lab, va=va, fontsize=7.5, color="0.25")
for alg in algs:
    rs = [r for r in rows if r["algorithm"] == alg.name and r["generator"] != "threshold_window"]
    grid = sorted({round(r["eps"], 6) for r in rs})
    worst, lo, hi = [], [], []
    for e in grid:
        er = [r for r in rs if abs(r["eps"] - e) < 1e-9]
        r = min(er, key=lambda r: r["estimate"])
        worst.append(r["estimate"]); lo.append(r["ci_lo"]); hi.append(r["ci_hi"])
    worst, lo, hi = map(np.array, (worst, lo, hi))
    ax.plot(grid, worst, marker="o", ms=3, color=colors[alg.name], label=alg.name)
    ax.fill_between(grid, lo, hi, color=colors[alg.name], alpha=0.15)
    tw = [r for r in rows if r["algorithm"] == alg.name and r["generator"] == "threshold_window"]
    if tw:
        r = min(tw, key=lambda r: r["estimate"])
        ax.plot(r["eps"], r["estimate"], marker="D", ms=6, mfc="none", color=colors[alg.name])
ax.plot([], [], "D", mfc="none", color="k", label="min over threshold_window (eps just above theta)")
ax.set_xlim(0, 2.0); ax.set_ylim(0, 1.02)
ax.set_xlabel("eps = max_i |1 - vhat_i / v_i|")
ax.set_ylabel("E[ALG] / v*")
ax.set_title("Empirical worst over generated families (n=6 exact, n=30 Monte Carlo)\n"
             "not the competitive ratio: a min over the instances tried only", fontsize=10)
ax.legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(SIM, "ratio_vs_eps.png"), dpi=150)
write_meta("ratio_vs_eps", seed=SEED, reps=REPS, mc_samples=MC_SAMPLES, eps_grid=EPS,
           families=list(g.DETERMINISTIC) + ["threshold_window"], n=[6, 30],
           runtime_s=time.time() - t_start, rows=len(rows))
print(f"{len(rows)} rows in {time.time() - t_start:.0f}s")
