"""Average-case ratio and switch rate as a function of predictor quality (error level), from a
strong predictor (small err) to a weak one (large err), for every learning-augmented plug-in.

Families: random_error and heavy_tailed (non-adversarial noise), n = 50, Monte Carlo.
For each (family, err) we draw INSTANCES instances and average E[ALG]/v* over them; CIs are
over instances. These are AVERAGE-case numbers, not worst-case bounds.
Output: results/sim/predictor_quality.csv and predictor_quality.png.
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
from secretary.evaluate import monte_carlo

SEED = 13
N = 50
INSTANCES = 30
MC = 300
ERRS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0]
FAMILIES = {"random_error": g.random_error, "heavy_tailed": g.heavy_tailed}

algs = learning_augmented()
rng = np.random.default_rng(SEED)
rows = []
t0 = time.time()
for fam, f in FAMILIES.items():
    for e in ERRS:
        per = {a.name: ([], []) for a in algs}
        for b in range(INSTANCES):
            inst = f(N, e, rng)
            s = int(rng.integers(2**31))
            for a in algs:
                est = monte_carlo(a, inst, MC, s)          # common arrival samples across algorithms
                per[a.name][0].append(est.mean)
                per[a.name][1].append(est.switch_rate)
        for a in algs:
            x, sw = map(np.array, per[a.name])
            h = 1.959963984540054 * x.std(ddof=1) / math.sqrt(len(x))
            rows.append({"family": fam, "err": e, "algorithm": a.name,
                         "params": json.dumps(a.params(), sort_keys=True), "n": N,
                         "instances": INSTANCES, "mc_samples_per_instance": MC, "seed": SEED,
                         "mean_ratio": x.mean(), "ci_lo": x.mean() - h, "ci_hi": x.mean() + h,
                         "min_ratio": x.min(), "switch_rate": sw.mean()})
with open(os.path.join(SIM, "predictor_quality.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

colors = {"dynkin": "tab:gray", "blind_trust": "tab:orange", "fujii_yoshida": "tab:blue",
          "fujii_yoshida_refined": "tab:cyan", "karisani_rosp": "tab:green", "karisani_cosp": "tab:red"}
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
for j, fam in enumerate(FAMILIES):
    for a in algs:
        rs = [r for r in rows if r["family"] == fam and r["algorithm"] == a.name]
        x = [r["err"] for r in rs]
        axes[0, j].plot(x, [r["mean_ratio"] for r in rs], marker="o", ms=3, color=colors[a.name], label=a.name)
        axes[0, j].fill_between(x, [r["ci_lo"] for r in rs], [r["ci_hi"] for r in rs], color=colors[a.name], alpha=0.15)
        if a.can_switch:
            axes[1, j].plot(x, [r["switch_rate"] for r in rs], marker="o", ms=3, color=colors[a.name], label=a.name)
    axes[0, j].set_title(f"{fam}, n={N}: mean E[ALG]/v* over {INSTANCES} instances (95% CI)", fontsize=9)
    axes[1, j].set_title(f"{fam}: switch rate", fontsize=9)
    axes[1, j].set_xlabel("prediction error level err (= eps)   strong predictor  ->  weak predictor")
    axes[0, j].set_ylim(0, 1.02); axes[1, j].set_ylim(-0.02, 1.02)
axes[0, 0].legend(fontsize=7.5)
fig.suptitle("Average case vs predictor quality (not worst-case bounds)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(SIM, "predictor_quality.png"), dpi=150)
write_meta("predictor_quality", seed=SEED, n=N, instances=INSTANCES, mc=MC, errs=ERRS,
           families=list(FAMILIES), runtime_s=time.time() - t0)
print(f"done in {time.time() - t0:.0f}s")
