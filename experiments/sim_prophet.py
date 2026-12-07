"""Stochastic benchmark (mentor item 1, synthetic version).

Each candidate i has its own value distribution LogNormal(mu_i, sigma = err), mu_i ~ Unif(0, 2).
True values are drawn from those distributions; the learning-augmented algorithms get one point
prediction per candidate from the same distribution (mean, median or one sample). The prophet
plug-in uses the distributions themselves (single threshold = median of the max).

Everything is reported as E[ALG]/E[max], labeled a stochastic benchmark, on its own table and
figure; never on the worst-case E[ALG]/v* axis.
Output: results/sim/prophet.csv, prophet.md, prophet.png.
"""
import csv
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import SIM, write_meta
from secretary import generators as g
from secretary.algorithms import Prophet, learning_augmented
from secretary.evaluate import stochastic
from secretary.viz.summary import stochastic_table

SEED = 17
N = 50
SAMPLES = 3000
ERRS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
POINTS = ["mean", "median", "sample"]

algs = [Prophet()] + learning_augmented()
rng = np.random.default_rng(SEED)
rows = []
t0 = time.time()
for point in POINTS:
    for e in ERRS:
        fam = g.stochastic_from_dists(N, e, rng, point=point)
        s = int(rng.integers(2**31))
        for a in algs:
            est = stochastic(a, fam, SAMPLES, s)
            d = est.as_dict()
            d.update({"family": fam.name, "algorithm": a.name, "point": point, "err": e, "n": N, "seed": s})
            rows.append(d)
with open(os.path.join(SIM, "prophet.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(SIM, "prophet.md"), "w") as fh:
    fh.write(f"# Prophet and learning-augmented algorithms, stochastic benchmark (seed {SEED})\n\n")
    fh.write(f"n = {N}, {SAMPLES} draws of (values, arrival times) per row. E[max] by numerical "
             "integration of 1 - prod_i F_i(x). CIs cover sampling noise in E[ALG] only.\n\n")
    fh.write(stochastic_table(rows) + "\n")

colors = {"prophet_median_max": "k", "dynkin": "tab:gray", "blind_trust": "tab:orange",
          "fujii_yoshida": "tab:blue", "fujii_yoshida_refined": "tab:cyan",
          "karisani_rosp": "tab:green", "karisani_cosp": "tab:red"}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
for ax, point in zip(axes, POINTS):
    for a in algs:
        rs = [r for r in rows if r["point"] == point and r["algorithm"] == a.name]
        ax.errorbar([r["err"] for r in rs], [r["ratio_to_emax"] for r in rs],
                    yerr=[[r["ratio_to_emax"] - r["lo"] for r in rs], [r["hi"] - r["ratio_to_emax"] for r in rs]],
                    marker="o", ms=3, capsize=2, color=colors[a.name], label=a.name)
    ax.axhline(0.5, color="0.5", ls=":", lw=0.9)
    ax.set_title(f"prediction = {point} of each candidate's distribution", fontsize=9)
    ax.set_xlabel("sigma of each lognormal (predictor spread)")
axes[0].set_ylabel("E[ALG] / E[max]")
axes[0].text(0.1, 0.51, "1/2 (Samuel-Cahn guarantee for prophet)", fontsize=7, color="0.4")
axes[-1].legend(fontsize=7)
fig.suptitle("Stochastic benchmark, E[ALG]/E[max] (not a worst-case competitive ratio). "
             "Values ~ LogNormal(mu_i, sigma), mu_i ~ Unif(0,2), n=50", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(SIM, "prophet.png"), dpi=150)
write_meta("prophet", seed=SEED, n=N, samples=SAMPLES, errs=ERRS, points=POINTS,
           dist_source="synthetic LogNormal(mu_i, sigma=err), mu_i ~ Unif(0, 2)", runtime_s=time.time() - t0)
print(f"done in {time.time() - t0:.0f}s")
