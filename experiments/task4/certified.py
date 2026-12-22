"""Task 4: for each test batch (data seed 0), the lower bound the batch's own profile certifies
for the chosen ordinal rules and Dynkin: max over k of P_1 + (v(k)/v(1)) sum_{2..k} P_j, next to
the exact ratio; and the heavy-tail prediction from each dataset's mean Hill index.
Output results/task4/certified.csv

    .venv/bin/python experiments/task4/certified.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_task4 import full_rank_probs                     # noqa: E402
from secretary.evaluate import cutoff_rank_probs          # noqa: E402
from secretary.instance_bounds import class_lp, pareto_limit  # noqa: E402

ch = pd.read_csv(os.path.join(ROOT, "results", "task4", "ordinal_choice.csv"))
feat = pd.read_csv(os.path.join(ROOT, "results", "task3", "batch_features.csv"))
rows = []
for ds, fn in (("markets", "manifold_batches"), ("llm", "llm_batches")):
    f = pd.read_csv(os.path.join(ROOT, "data", "frozen", f"{fn}_dataseed0.csv"))
    te = f[~f.is_train]
    n = int(te.groupby("batch").size().iloc[0])
    rules = {"dynkin_1e": cutoff_rank_probs(n, 1 / math.e)}
    for fl in (0.0, 0.3):
        c = ch[(ch.dataset == ds) & (ch.floor == fl)].iloc[0]
        r = class_lp(n, int(c.k), float(c.delta), fl)
        rules[f"ordinal_floor{fl:g}_k{int(c.k)}_d{c.delta:g}"] = full_rank_probs(r["p"], n)
    for bt, g in te.groupby("batch"):
        s = np.sort(g.actual.values)[::-1]
        for name, P in rules.items():
            S = np.cumsum(P)
            cert = float(np.max(S[0] + (s / s[0]) * (S - S[0])))
            rows.append(dict(dataset=ds, batch=bt, rule=name, exact=float(P @ s / s[0]), certified=cert))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "task4", "certified.csv"), index=False)
print(df.groupby(["dataset", "rule"])[["exact", "certified"]].mean().round(4))
for ds, g in feat.groupby("dataset"):
    a = g.hill.mean()
    print(ds, "mean Hill", round(a, 2), "Pareto prediction", round(pareto_limit(a), 4), "actual", round(g.ratio.mean(), 4))
