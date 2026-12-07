"""Research: does a value-aware coin for ihat (TieredKarisani, two tiers: lo vs mid=hi) beat
Algorithm 1 in COSP? Outer search over parameters; inner objective = worst ratio the adversary
finds at n = 3 (exact evaluator). Results are ADVERSARY-FOUND upper bounds on each parameter
setting's ratio, not certified bounds. The best setting is re-attacked at n = 4 and 5 with fresh
seeds. Baseline: Algorithm 1 at the verifier-optimal parameters (0.26485, results/verifier/AUDIT.md).
"""
import json, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np
from scipy.optimize import differential_evolution
from secretary.adversary import search
from secretary.algorithms.tiered import TieredKarisani

OUT = os.path.join(ROOT, "results", "research")
THETA = 0.58
log = open(os.path.join(OUT, "tiered_cosp_log.txt"), "w")


def make(x):
    tau, beta, g_lo, g_mid, d_lo, d_mid = x
    return TieredKarisani(THETA, tau, (g_lo, g_mid, g_mid), (d_lo, d_mid, d_mid), beta)


def adv(x, ns=(3,), seeds=(0,), n_random=250, n_polish=5):
    if not (0 < x[0] < x[1] < 1):
        return 0.0
    a = make(x)
    return min(search(a, n, seed=s, n_random=n_random, n_polish=n_polish, theta=THETA).recheck["ratio"]
               for n in ns for s in seeds)


t0 = time.time()
evals = []
def f(x):
    v = adv(x)
    evals.append((v, list(x)))
    print(f"{time.time()-t0:7.0f}s {v:.4f} {np.round(x, 4).tolist()}", file=log, flush=True)
    return -v

base = [0.3748, 0.6397, 0.2649, 0.2649, 0.4523, 0.4523]       # Algorithm 1, verifier-optimal
res = differential_evolution(f, bounds=[(0.2, 0.5), (0.45, 0.85), (0, 1), (0, 1), (0, 1), (0, 1)],
                             seed=3, maxiter=14, popsize=8, polish=False, init="sobol", x0=base, tol=1e-6)
best = sorted(evals, key=lambda e: -e[0])[:5]
report = {"theta": THETA, "baseline_alg1_verifier_optimal": 0.26485, "top5_search_n3": best}
for v, x in best[:3]:
    report.setdefault("rechecks", []).append(
        {"x": x, "n3": v, "n4_n5_fresh": adv(x, ns=(3, 4, 5), seeds=(11, 12), n_random=800, n_polish=12)})
report["runtime_s"] = time.time() - t0
json.dump(report, open(os.path.join(OUT, "tiered_cosp.json"), "w"), indent=2)
print(json.dumps(report, indent=1))
