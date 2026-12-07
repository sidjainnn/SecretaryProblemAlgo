"""Re-optimize Algorithm 1's ROSP parameters (tau, gamma, delta) under the case analysis with the
m = 1 tightening (AUDIT.md A4). Search on a coarse grid (T = 8), then re-certify the best point on
the full grid (T = 20 plus large values) under both readings of k. theta only enters through
r_theta in Case 6.1; the search uses theta = 0.63 and the result is re-certified at the smallest
theta with r_theta <= c, so that max{c, (1-eps)/(1+eps)} holds without a threshold window.
VERIFIER numbers (numerical), not symbolic proofs."""
import json, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np
from scipy.optimize import differential_evolution
from secretary.verifier.certify import certify

OUT = os.path.join(ROOT, "results", "research")


def val(x, theta=0.63, T=8, large=(15, 40, 150), kconvs=("excl",)):
    tau, gam, dl = x
    P = {"theta": theta, "tau": tau, "gamma": gam, "delta": dl}
    return min(certify(P, "ROSP", kconv=k, variant="tight_m1", T=T, large=large)[0].value for k in kconvs)


def neg(x):
    return -val(x)


if __name__ == "__main__":
    t0 = time.time()
    res = differential_evolution(neg, bounds=[(0.2, 0.5), (0, 1), (0, 1)], seed=5, maxiter=25, popsize=10,
                                 polish=False, init="sobol", x0=[0.33, 0.34, 0.66], workers=8,
                                 updating="deferred", tol=1e-7)
    x = res.x.tolist()
    c_paper_full = val([0.33, 0.34, 0.66], T=20, large=(30, 60, 120, 400), kconvs=("excl", "lit"))
    c_full = val(x, T=20, large=(30, 60, 120, 400), kconvs=("excl", "lit"))
    theta_clean = (1 - c_full) / (1 + c_full)
    c_clean = val(x, theta=theta_clean, T=20, large=(30, 60, 120, 400), kconvs=("excl", "lit"))
    P = {"theta": 0.63, "tau": x[0], "gamma": x[1], "delta": x[2]}
    _, per, _ = certify(P, "ROSP", variant="tight_m1")
    rep = {"best_tau_gamma_delta": x, "coarse_value": -res.fun, "full_value_theta_0.63": c_full,
           "paper_params_full_value": c_paper_full, "theta_clean": theta_clean,
           "full_value_theta_clean": c_clean,
           "per_case_min": {c: [r.value, r.m, r.k, r.m2] for c, r in per.items()},
           "runtime_s": time.time() - t0}
    json.dump(rep, open(os.path.join(OUT, "rosp_params.json"), "w"), indent=2)
    print(json.dumps(rep, indent=1))
