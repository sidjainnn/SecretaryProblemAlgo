"""Check the robustness upper bounds of the two new papers with LP / Bellman computations.

1. Balkanski et al. (arXiv 2612.13514), Section 4.4 and Appendix C.3, Table 2: the compact LP on
   the hard family (k in {1..K} high candidates above every prediction, everyone else exact).
   (a) solve the primal exactly with HiGHS for moderate n (the best robustness ANY 1-consistent
       algorithm can reach on this family at that n);
   (b) evaluate the paper's dual certificate (lambda = 0.251, 0.547, 0.017, 0.084, 0.089, 0.01,
       0.002 at k = 1, 4, 5, 11, 12, 24, 25; mu backward-greedy) at n = 500 and confirm the
       claimed "dual objective < 0.307".
2. Chen and Tang (arXiv 2612.14669), Section 3.2 and Appendix B.2: the Bayesian value F_N(pi)
   of the sentinel problem, eqs. (10)-(11), for their prior (N = 48), which upper-bounds S*
   (they report S* < 0.30607644165); and the same Bellman value for Balkanski et al.'s lambda.

Coefficients (derived in results/new_papers/AUDIT.md, items LP-1 to LP-3):
  w^k_{t,j} = (1/k) C(t-1, j) C(n-t, k-j-1) / C(n, k)
  A_{t,j -> t',j'} = (1/(j+1)) C(t-1, j) C(t'-t-1, j'-j-1) / C(t'-1, j')
  F_{t,j} = (t - j - 1) / (n (j + 1))

secretary.instance_bounds.class_lp (Task 4, the Buchbinder-Jain-Singh LP) has no prediction
model, so it cannot express this family; the LP is built here with the same sparse HiGHS
approach. Run from the repo root: .venv/bin/python experiments/new_papers/lp_upper_bound.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "new_papers"

LAMBDA_PAPER = {1: 0.251, 4: 0.547, 5: 0.017, 11: 0.084, 12: 0.089, 24: 0.01, 25: 0.002}
PRIOR_CT = {1: 251305556587, 4: 547344686593, 5: 16525720052, 11: 83638495674,
            12: 89340957371, 24: 9809208699, 25: 1977965038, 48: 57409986}   # / 1e12


def lC(a, b):
    """log C(a, b), -inf where the binomial is zero (b < 0 or b > a)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = gammaln(a + 1) - gammaln(b + 1) - gammaln(np.maximum(a - b, 0) + 1)
    return np.where((b >= 0) & (a >= b), val, -np.inf)


def states(n, K):
    return [(t, j) for t in range(1, n + 1) for j in range(0, min(K - 1, t - 1) + 1)]


def w_coef(n, K):
    """W[k-1, s] = w^k_{t,j} for state s = (t, j)."""
    S = states(n, K)
    t = np.array([s[0] for s in S], float)
    j = np.array([s[1] for s in S], float)
    W = np.zeros((K, len(S)))
    for k in range(1, K + 1):
        W[k - 1] = np.exp(lC(t - 1, j) + lC(n - t, k - j - 1) - lC(n, k)) / k
    return S, W


def F_coef(n, S):
    return np.array([(t - j - 1) / (n * (j + 1)) for t, j in S])


def A_row(t, j, tp, jp):
    """A_{t,j -> tp,jp} (vectorized over tp, jp)."""
    num = lC(t - 1, j) + lC(tp - t - 1, jp - j - 1)
    den = lC(tp - 1, jp)
    # a state (t', j') with j' > t' - 1 does not exist (den = -inf): its coefficient is 0, not NaN
    ok = np.isfinite(num) & np.isfinite(den)
    with np.errstate(invalid="ignore"):
        return np.where(ok, np.exp(np.where(ok, num - den, 0.0) - math.log(j + 1)), 0.0)


def solve_primal(n, K=25):
    """max beta s.t. sum_s w^k_s x_s >= beta (k = 1..K); x_s + sum_{s' -> s} A x_{s'} + F_s <= 1."""
    S, W = w_coef(n, K)
    F = F_coef(n, S)
    idx = {s: q for q, s in enumerate(S)}
    ns = len(S)
    rows, cols, vals = [], [], []
    for q, (t, j) in enumerate(S):
        rows.append(q); cols.append(q); vals.append(1.0)
        if j == 0:
            continue
        tp = np.arange(1, t)
        for jp in range(0, j):
            tt = tp[tp - 1 >= jp]
            if len(tt) == 0:
                continue
            a = A_row(tt.astype(float), float(jp), float(t), float(j))
            for t0, av in zip(tt, a):
                if av > 0:
                    rows.append(q); cols.append(idx[(int(t0), jp)]); vals.append(float(av))
    # robustness rows: beta - sum_s w^k_s x_s <= 0
    r0 = ns
    for k in range(K):
        nz = np.nonzero(W[k])[0]
        rows += [r0 + k] * len(nz); cols += list(nz); vals += list(-W[k, nz])
        rows.append(r0 + k); cols.append(ns); vals.append(1.0)
    A = coo_matrix((vals, (rows, cols)), shape=(ns + K, ns + 1)).tocsr()
    b = np.r_[1.0 - F, np.zeros(K)]
    c = np.zeros(ns + 1); c[-1] = -1.0
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * (ns + 1), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    lam = -res.ineqlin.marginals[ns:]          # dual weights on the K robustness rows
    return {"n": n, "K": K, "value": float(-res.fun), "states": ns, "nnz": int(A.nnz),
            "runtime_s": time.perf_counter() - t0,
            "dual_lambda": {int(k + 1): float(l) for k, l in enumerate(lam) if l > 1e-6}}


def dual_certificate(n, lam: dict, K=25):
    """Balkanski et al. proof of Lemma 12: mu_{t,j} = max{0, sum_k w^k_{t,j} lam_k -
    sum_{t'>t, j'>j} A_{t,j->t',j'} mu_{t',j'}}, backward in t. Returns the dual objective
    sum (1 - F_{t,j}) mu_{t,j} (an upper bound on the primal optimum by weak duality; the dual
    constraint sum_k lam_k >= 1 is checked)."""
    assert sum(lam.values()) >= 1 - 1e-12
    S, W = w_coef(n, K)
    F = F_coef(n, S)
    lamv = np.zeros(K)
    for k, l in lam.items():
        lamv[k - 1] = l
    rhs = lamv @ W
    J = K                                       # j in 0..K-1
    mu = np.zeros((n + 2, J))                   # mu[t, j]
    obj = 0.0
    sidx = {s: q for q, s in enumerate(S)}
    tgrid = np.arange(1, n + 1, dtype=float)
    for t in range(n, 0, -1):
        for j in range(0, min(K - 1, t - 1) + 1):
            s = 0.0
            if t < n and j < J - 1:
                tp = tgrid[t:]                                # t' = t+1..n
                jp = np.arange(j + 1, J, dtype=float)
                A = A_row(float(t), float(j), tp[:, None], jp[None, :])
                s = float(np.sum(A * mu[t + 1:n + 1, j + 1:J]))
            q = sidx[(t, j)]
            m = max(0.0, rhs[q] - s)
            mu[t, j] = m
            obj += (1.0 - F[q]) * m
    return obj


def bellman_value(prior: dict, grid: int = 200001) -> float:
    """Chen and Tang eqs. (10)-(11): F_N(pi) = int_0^1 x max{A_1(x), C_1(x)} dx with
    A_j(x) = sum_m pi_m C(m-1, j-1) x^(m-j), C_N = 0,
    C_j(x) = int_0^x [max{A_{j+1}, C_{j+1}} + j C_{j+1}] dy. Trapezoid on a uniform grid."""
    tot = sum(prior.values())
    pi = {m: p / tot for m, p in prior.items()}
    N = max(pi)
    x = np.linspace(0.0, 1.0, grid)
    dx = x[1] - x[0]

    def A(j):
        out = np.zeros_like(x)
        for m, p in pi.items():
            if m >= j:
                out += p * math.comb(m - 1, j - 1) * x ** (m - j)
        return out

    C = np.zeros_like(x)                                   # C_N
    for j in range(N - 1, 0, -1):
        Aj1 = A(j + 1)
        integrand = np.maximum(Aj1, C) + j * C
        C = np.r_[0.0, np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dx)]
    f = x * np.maximum(A(1), C)
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * dx))


def main(ns=(26, 50, 100, 150), cert_n=500):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    out = {"primal": [], "certificate": {}, "bellman": {}}
    for n in ns:
        r = solve_primal(n)
        out["primal"].append(r)
        print(f"primal n={n}: optimum {r['value']:.6f} ({r['states']} states, {r['runtime_s']:.1f}s); "
              f"dual lambda {r['dual_lambda']}", flush=True)
    for n in sorted({cert_n} | set(ns)):
        v = dual_certificate(n, LAMBDA_PAPER)
        out["certificate"][str(n)] = v
        print(f"paper's dual certificate at n={n}: {v:.6f}", flush=True)
    out["bellman"]["chen_tang_prior_N48"] = bellman_value(PRIOR_CT)
    out["bellman"]["balkanski_lambda_K25"] = bellman_value(LAMBDA_PAPER)
    print("Bellman F_N(pi):", out["bellman"], flush=True)
    out["runtime_s"] = time.perf_counter() - t0
    out["sources"] = {"lambda": "Balkanski et al. proof of Lemma 12", "prior": "Chen and Tang App. B.2"}
    (OUT / "lp_upper_bound.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
