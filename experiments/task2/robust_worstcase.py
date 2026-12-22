"""Task 2: worst case of the robust prophet variants next to FY and Algorithm 1 (ROSP).
Worst-case search (secretary.adversary.search, exact recheck) for n = 2..5, plus the exact ratio
at eps = 0 (consistency). Robust prophet has no distributions here: its prior is
LogNormal(log vhat_i, sigma). Output: results/task2/robust_worstcase.csv

    .venv/bin/python experiments/task2/robust_worstcase.py
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary import generators as G                                   # noqa: E402
from secretary.adversary import search                                  # noqa: E402
from secretary.algorithms import FujiiYoshida, Karisani, RobustProphet  # noqa: E402
from secretary.evaluate import exact                                    # noqa: E402

rows = []
for alg in [FujiiYoshida(), Karisani.rosp(), RobustProphet(), RobustProphet(cap=True),
            RobustProphet(sigma=0.2, cap=True)]:
    t0 = time.time()
    for n in (2, 3, 4, 5):
        r = search(alg, n, theta=alg.theta, n_random=300, n_structured=40, n_polish=6, maxiter=400, seed=n)
        c = exact(alg, G.random_error(n, 0.0, np.random.default_rng(n))).mean
        rows.append(dict(algorithm=alg.name, params=str(alg.params()), n=n, worst_found=r.recheck["ratio"],
                         eps_at_worst=r.eps, ratio_at_eps0=c, seconds=time.time() - t0))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "task2", "robust_worstcase.csv"), index=False)
