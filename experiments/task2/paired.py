"""Task 2: paired differences on real batches (expected over random orders), each rule minus
Dynkin and minus Algorithm 1, bootstrap over batches with all seeds of a batch kept together.
Input results/task2/real_by_batch.csv.gz (from run_real.py). Output results/task2/paired.csv

    .venv/bin/python experiments/task2/paired.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary.stats import paired_bootstrap  # noqa: E402

df = pd.read_csv(os.path.join(ROOT, "results", "task2", "real_by_batch.csv.gz"))
df["batch"] = df["dataset"] + ":" + df["batch"].astype(str)
rows = []
for ds, g in df.groupby("dataset"):
    for ref in ("dynkin", "karisani_rosp"):
        b = g[g.algorithm == ref][["batch", "seed", "value", "p_best", "vmax"]]
        for alg in sorted(set(g.algorithm) - {ref}):
            a = g[g.algorithm == alg][["batch", "seed", "value", "p_best", "vmax"]]
            for met in ("ratio_of_sums", "mean_batch_ratio", "p_best"):
                r = paired_bootstrap(a, b, met, key=("batch", "seed"), n_boot=4000)
                rows.append(dict(dataset=ds, algorithm=alg, minus=ref, **r))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "results", "task2", "paired.csv"), index=False)
p = out[out.metric == "ratio_of_sums"]
print(p[["dataset", "algorithm", "minus", "diff", "lo", "hi", "within_noise"]].round(3).to_string())

# Against Dynkin with the cutoff chosen on history batches (Task 1: markets 0.07, LLM 0.12).
# Task 1 stored the sweep per seed, so this comparison is paired over the 10 seeds (t-interval).
import numpy as np                                   # noqa: E402
from secretary.stats import seed_interval            # noqa: E402
sw = pd.read_csv(os.path.join(ROOT, "results", "task1", "cutoff_sweep.csv"))
best = pd.read_csv(os.path.join(ROOT, "results", "task1", "cutoff_best.csv")).set_index("dataset")
raw = pd.read_csv(os.path.join(ROOT, "results", "task2", "real_by_batch.csv.gz"))
rows = []
for ds in ("markets", "llm"):
    ts = best.loc[ds, "tau_star_from_history"]
    ref = sw[(sw.dataset == ds) & (sw.split == "test") & np.isclose(sw.tau, ts)].set_index("seed").ratio_of_sums
    g = raw[raw.dataset == ds]
    for alg, h in g.groupby("algorithm"):
        per = h.groupby("seed").apply(lambda x: x.value.sum() / x.vmax.sum())
        d = (per - ref).dropna()
        si = seed_interval(d.values)
        rows.append(dict(dataset=ds, algorithm=alg, tuned_tau=ts, minus_tuned_dynkin=d.mean(), **si))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(ROOT, "results", "task2", "vs_tuned_dynkin.csv"), index=False)
print(t.round(3).to_string())
