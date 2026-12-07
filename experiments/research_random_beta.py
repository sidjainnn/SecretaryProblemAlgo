"""Track A: optimize (tau, gamma, delta) jointly with a distribution for beta (inner LP) under the
case analysis with the m = 1 tightening. Coarse search on T = 12, then the best point is
re-solved on the full grid (T = 20, large values 30..400) and with both readings of k.
VERIFIER numbers (numerical enumeration of case formulas), not symbolic proofs."""
import json, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np
from scipy.optimize import minimize
from secretary.verifier.random_beta import best_distribution

OUT = os.path.join(ROOT, "results", "research")
os.makedirs(OUT, exist_ok=True)
THETA = 0.58
BG = np.round(np.linspace(0.02, 0.98, 49), 4)
log = open(os.path.join(OUT, "random_beta_log.txt"), "w")
t0 = time.time()


def P_of(x):
    tau, gam, dl = x
    return {"theta": THETA, "tau": tau, "beta": None, "gamma": gam, "delta": dl}


def obj(x, **kw):
    if not (0.05 < x[0] < 0.6 and 0 <= x[1] <= 1 and 0 <= x[2] <= 1):
        return 1.0
    v = best_distribution(P_of(x), BG, T=12, large=(20, 40, 120), **kw)[0]
    print(f"{time.time()-t0:6.0f}s {v:.5f} {np.round(x,4).tolist()}", file=log, flush=True)
    return -v


best = None
for x0 in ([0.37, 0.27, 0.46], [0.33, 0.3, 0.6], [0.3, 0.25, 0.5], [0.4, 0.3, 0.4]):
    r = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 120, "xatol": 1e-4, "fatol": 1e-6})
    if best is None or r.fun < best.fun:
        best = r
x = best.x
full = {}
for kconv in ("excl", "lit"):
    v, w, bind = best_distribution(P_of(x), BG, kconv=kconv)
    full[kconv] = {"value": v, "support": [[float(b), float(p)] for b, p in zip(BG, w) if p > 1e-6],
                   "binding": bind[:12]}
rep = {"theta": THETA, "tau_gamma_delta": x.tolist(), "coarse_value": -best.fun, "full_grid": full,
       "theta_window_note": "r_theta = (1-theta)/(1+theta) = %.4f" % ((1 - THETA) / (1 + THETA)),
       "runtime_s": time.time() - t0}
json.dump(rep, open(os.path.join(OUT, "random_beta.json"), "w"), indent=2, default=str)
print(json.dumps(rep, indent=1, default=str))
