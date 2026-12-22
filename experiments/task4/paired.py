"""Task 4: paired differences on test batches, ordinal class rule minus single cutoff, both
chosen on history batches under the same worst-case floor. Bootstrap over batches, seeds kept
together. Output results/task4/paired.csv

    .venv/bin/python experiments/task4/paired.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary.stats import paired_bootstrap  # noqa: E402

df = pd.read_csv(os.path.join(ROOT, "results", "task4", "real_ordinal.csv.gz"))
df["batch"] = df.batch.astype(str)
rows = []
for (ds, fl), g in df.groupby(["dataset", "floor"]):
    a = g[g.rule == "ordinal"][["batch", "seed", "value", "p_best", "vmax"]]
    b = g[g.rule == "cutoff"][["batch", "seed", "value", "p_best", "vmax"]]
    for met in ("ratio_of_sums", "mean_batch_ratio", "p_best"):
        r = paired_bootstrap(a, b, met, key=("batch", "seed"), n_boot=4000)
        rows.append(dict(dataset=ds, floor=fl, ordinal=a.value.sum() / a.vmax.sum(), cutoff=b.value.sum() / b.vmax.sum(),
                         cutoff_tau=g[g.rule == "cutoff"].tau.iloc[0], **r))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "results", "task4", "paired.csv"), index=False)
print(out[["dataset", "floor", "metric", "ordinal", "cutoff", "cutoff_tau", "diff", "lo", "hi"]].round(4).to_string())
