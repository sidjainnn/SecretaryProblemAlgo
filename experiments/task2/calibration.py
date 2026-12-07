"""Task 2: is the per-candidate (prediction x training residual) model calibrated on test batches?
Both cap modes: "clip" (values above the cap become a point mass at the cap; the first version)
and "condition" (distribution conditioned on value <= cap; what run_real.py uses). Cap: 100 on
Manifold, the largest history value on LLM in condition mode.
For each test batch, PIT of the batch maximum: u = prod_i F_i(v*) = P_model(max <= observed max).
Calibrated model: u ~ Uniform(0, 1) across batches. Also the per-candidate PIT F_i(v_i).
Data seed 0 (frozen Meeting 4 batches). Output: results/task2/calibration.csv and printed summary.

    .venv/bin/python experiments/task2/calibration.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary import realdata as R  # noqa: E402

FILES = {"markets": ("manifold_batches", "pred_provided", 100 + 1e-5), "llm": ("llm_batches", "pred_lgbm", np.inf)}
rows = []
for (ds, (fn, pcol, cap)), mode in [(x, md) for x in FILES.items() for md in ("clip", "condition")]:
    f = pd.read_csv(os.path.join(ROOT, "data", "frozen", f"{fn}_dataseed0.csv"))
    tr, te = f[f.is_train], f[~f.is_train]
    if mode == "condition" and ds == "llm":
        cap = float(tr.actual.max())
    m = R.fit_residual_model(tr.actual.values, tr[pcol].values, "residual_binned", "seed 0", upper=cap, cap_mode=mode)
    for bt, g in te.groupby("batch"):
        d = m.dists(g[pcol].values)
        v = g.actual.values
        pit_i = np.array([di.cdf(x) for di, x in zip(d, v)])
        u_max = float(np.exp(sum(np.log(max(di.cdf(v.max()), 1e-300)) for di in d)))
        rows.append(dict(dataset=ds, cap_mode=mode, batch=bt, pit_max=u_max, pit_cand_mean=pit_i.mean(),
                         pit_cand_share_above_09=float(np.mean(pit_i > 0.9)), vmax=v.max()))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "task2", "calibration.csv"), index=False)
for (ds, mode), g in df.groupby(["dataset", "cap_mode"]):
    print(ds, mode, f"batches {len(g)}; PIT of batch max: mean {g.pit_max.mean():.3f} (calibrated 0.5), "
              f"share < 0.5: {np.mean(g.pit_max < 0.5):.2f}, share < 1/e: {np.mean(g.pit_max < 1 / np.e):.2f}; "
              f"candidate PIT mean {g.pit_cand_mean.mean():.3f} (0.5), share of candidates > 0.9: "
              f"{g.pit_cand_share_above_09.mean():.3f} (0.1)")
