"""Instance-dependent guarantees for the cutoff (Dynkin-type) rule (Task 4).

Model: continuous time, arrival times i.i.d. Uniform(0, 1), distinct values v(1) > v(2) > ...
> v(n) > 0 (ranks), cutoff rule with threshold tau: reject arrivals before tau, then hire the
first arrival better than everything seen so far. P_j(n, tau) = P(hire rank j)
(secretary.evaluate.cutoff_rank_probs).

S_k(n, tau) = P(hire one of the top k) = sum_{j<=k} P_j. Closed form (topk_prob):
    S_k = (1 - tau) - (1 - tau)^k + k tau sum_{j=k+1}^{n} (1 - tau)^(j-1)/(j - 1) + k (1 - tau)^n / n
for 1 <= k <= n. Derivation: let r be the best rank among arrivals before tau (r = none w.p.
(1 - tau)^n, r = j w.p. tau (1 - tau)^(j-1)). If 2 <= r <= k the rule surely hires one of ranks
1..r-1, all in the top k. If r > k it hires the first post-tau arrival among ranks 1..r-1, which is
uniform over them, so in the top k w.p. k/(r-1). If nobody arrives before tau it hires the first
arrival, in the top k w.p. k/n. If r = 1 nobody is hired.
Limit n -> infinity: S_k(tau) = (1 - tau) - (1 - tau)^k + k tau sum_{m>=k} (1 - tau)^m / m and
P_j(tau) = tau int_tau^1 (1 - t)^(j-1) / t dt.

class_bound: for the class C(k, delta) of instances with at least k candidates worth at least
(1 - delta) v*, inf over the class of E[ALG]/v* = S_1 + (1 - delta)(S_k - S_1), attained in the
limit by one value 1, k - 1 values just above 1 - delta, the rest near 0.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate, special
from scipy.optimize import minimize_scalar

from .evaluate import cutoff_rank_probs


def topk_prob(n: int, tau: float, k: int) -> float:
    if k >= n:
        return 1.0 - tau
    q = 1.0 - tau
    j = np.arange(k + 1, n + 1)
    tail = k * tau * float(np.sum(q ** (j - 1) / (j - 1)))
    return q - q ** k + tail + k * q ** n / n


def topk_prob_inf(tau: float, k: int) -> float:
    q = 1.0 - tau
    if tau <= 0:
        return 1.0
    # sum_{m>=k} q^m/m = -log(1-q) - sum_{m<k} q^m/m
    head = sum(q ** m / m for m in range(1, k))
    return q - q ** k + k * tau * (-math.log(tau) - head)


def rank_probs_inf(tau: float, jmax: int) -> np.ndarray:
    """P_j(tau) for j = 1..jmax in the n -> infinity limit (vectorized topk_prob_inf)."""
    q = 1.0 - tau
    k = np.arange(1, jmax + 1)
    terms = q ** k / k
    head = np.r_[0.0, np.cumsum(terms)[:-1]]              # sum_{m<k} q^m/m
    s = q - q ** k + k * tau * (-math.log(tau) - head)
    return np.diff(np.r_[0.0, s])


def class_bound(tau: float, k: int, delta: float, n: int | None = None) -> float:
    s1 = topk_prob(n, tau, 1) if n else topk_prob_inf(tau, 1)
    sk = topk_prob(n, tau, k) if n else topk_prob_inf(tau, k)
    return s1 + (1.0 - delta) * (sk - s1)


def best_tau(k: int, delta: float, n: int | None = None) -> tuple[float, float]:
    """Cutoff maximizing class_bound(k, delta); returns (tau, bound)."""
    r = minimize_scalar(lambda t: -class_bound(t, k, delta, n), bounds=(1e-4, 0.9999), method="bounded",
                        options={"xatol": 1e-7})
    return float(r.x), float(-r.fun)


def batch_profile_bound(values, tau: float) -> dict:
    """Best class bound a batch certifies: max over k of S_1 + (v(k)/v(1))(S_k - S_1), next to
    the exact ratio sum_j P_j v(j)/v(1)."""
    s = np.sort(np.asarray(values, float))[::-1]
    n = len(s)
    P = cutoff_rank_probs(n, tau)
    S = np.cumsum(P)
    cand = S[0] + (s / s[0]) * (S - S[0])
    k = int(np.argmax(cand)) + 1
    return {"bound": float(cand[k - 1]), "k": k, "delta": float(1 - s[k - 1] / s[0]),
            "exact": float(P @ s / s[0])}


# ------------------------------------------------------------------ heavy-tailed i.i.d. limit
def frechet_ratio_moment(j: int, alpha: float) -> float:
    """E[(Gamma_1/Gamma_j)^(1/alpha)] = Gamma(1 + 1/alpha) Gamma(j) / Gamma(j + 1/alpha), the
    limit of E[(v(j)/v(1))] for i.i.d. values with a regularly varying tail of index alpha."""
    a = 1.0 / alpha
    return float(math.exp(special.gammaln(1 + a) + special.gammaln(j) - special.gammaln(j + a)))


def pareto_limit(alpha: float, tau: float = 1 / math.e, jmax: int = 4000) -> float:
    """lim_n E[ALG]/E-normalized... precisely lim_n E[ sum_j P_j v(j)/v(1) ] for the cutoff
    rule on n i.i.d. values whose tail is regularly varying with index alpha (Frechet domain).
    The tail beyond jmax is bounded by P(rank > jmax) * moment(jmax) and added (tiny)."""
    P = rank_probs_inf(tau, jmax)
    m = np.array([frechet_ratio_moment(j, alpha) for j in range(1, jmax + 1)])
    rest = max(0.0, (1 - tau) - P.sum())
    return float(P @ m + rest * m[-1])


def pareto_best_tau(alpha: float) -> tuple[float, float]:
    r = minimize_scalar(lambda t: -pareto_limit(alpha, t, 1500), bounds=(1e-3, 0.999), method="bounded",
                        options={"xatol": 1e-5})
    return float(r.x), float(-r.fun)


# ------------------------------------------------------ optimal ordinal rule for the class (LP)
def _lcomb(a, b):
    from scipy.special import gammaln
    return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def rank_given_relative(n: int, k: int) -> np.ndarray:
    """R[i-1, s-1, j-1] = P(overall rank j | the i-th arrival has relative rank s)
    = C(j-1, s-1) C(n-j, i-s) / C(n, i), for s, j <= k."""
    R = np.zeros((n, k, k))
    for i in range(1, n + 1):
        for s in range(1, min(i, k) + 1):
            for j in range(s, k + 1):
                if i - s <= n - j:
                    R[i - 1, s - 1, j - 1] = math.exp(_lcomb(j - 1, s - 1) + _lcomb(n - j, i - s) - _lcomb(n, i))
    return R


def class_lp(n: int, k: int, delta: float, floor: float = 0.0):
    """Best guarantee over the class C(k, delta) for any ORDINAL algorithm (sees only relative
    ranks and arrival positions; n known) under random order: the Buchbinder-Jain-Singh LP
    (Secretary problems via linear programming, IPCO 2010 / Math. OR 2014) with rank weights
    w_1 = 1, w_2..w_k = 1 - delta, 0 beyond k.
    Why this is the class guarantee: for an ordinal algorithm E[ALG]/v* = sum_j P(hire rank j)
    v(j)/v(1); over C(k, delta) the infimum puts v(2..k) at (1 - delta) v* and the rest near 0.
    floor: also require P(hire rank 1) >= floor, which is the algorithm's worst-case ratio over
    ALL instances (an ordinal algorithm's infimum over every instance is P(hire the best)).
    Variables p[i, s] = P(hire the i-th arrival and it has relative rank s), s <= k, and the
    cumulative F_i = sum_{i' <= i, s} p[i', s]; constraints i p[i, s] + F_{i-1} <= 1 (BJS).
    Returns dict(value, p (n x k), rank_probs (P(hire rank j), j <= k), worst_case)."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    R = rank_given_relative(n, k)
    w = np.r_[1.0, np.full(k - 1, 1.0 - delta)]
    npv = n * k
    nv = npv + n                                       # p then F_1..F_n
    c = np.zeros(nv)
    c[:npv] = -(R @ w).reshape(-1)
    ub_r, ub_c, ub_v, b_ub = [], [], [], []
    row = 0
    for i in range(1, n + 1):
        for s in range(1, min(i, k) + 1):
            ub_r.append(row); ub_c.append((i - 1) * k + s - 1); ub_v.append(float(i))
            if i > 1:
                ub_r.append(row); ub_c.append(npv + i - 2); ub_v.append(1.0)
            b_ub.append(1.0); row += 1
    if floor > 0:                                      # -P(hire rank 1) <= -floor
        for i in range(1, n + 1):
            ub_r.append(row); ub_c.append((i - 1) * k); ub_v.append(-R[i - 1, 0, 0])
        b_ub.append(-floor); row += 1
    A_ub = coo_matrix((ub_v, (ub_r, ub_c)), shape=(row, nv)).tocsr()
    eq_r, eq_c, eq_v = [], [], []
    for i in range(1, n + 1):                          # F_i - F_{i-1} - sum_s p[i, s] = 0
        eq_r.append(i - 1); eq_c.append(npv + i - 1); eq_v.append(1.0)
        if i > 1:
            eq_r.append(i - 1); eq_c.append(npv + i - 2); eq_v.append(-1.0)
        for s in range(1, k + 1):
            eq_r.append(i - 1); eq_c.append((i - 1) * k + s - 1); eq_v.append(-1.0)
    A_eq = coo_matrix((eq_v, (eq_r, eq_c)), shape=(n, nv)).tocsr()
    ub = np.ones(nv)
    for i in range(1, n + 1):
        ub[(i - 1) * k + min(i, k):i * k] = 0.0       # relative rank > i impossible
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.zeros(n), bounds=list(zip(np.zeros(nv), ub)),
                  method="highs")
    if res.status != 0:
        return {"value": float("nan"), "status": res.message}
    p = np.clip(res.x[:npv].reshape(n, k), 0, None)
    rp = np.einsum("is,isj->j", p, R)
    return {"value": float(-res.fun), "p": p, "rank_probs": rp, "worst_case": float(rp[0])}
