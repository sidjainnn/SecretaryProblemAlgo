"""Worst-case search over instances (gate 5).

Search results can only REFUTE a claimed bound or SUPPORT it; they never prove one.

Parameterization: n candidates, x = (log v_1..v_n, log(vhat_1/v_1)..log(vhat_n/v_n)). The ratio is
scale invariant, so this covers every instance of size n. Optionally restrict eps to a band
[eps_lo, eps_hi] (penalty outside), to trace the worst case as a function of eps.

Objective:
  n <= EXACT_MAX_N : the exact evaluator (deterministic, no sampling noise).
  n >  EXACT_MAX_N : Monte Carlo with common random numbers (the same arrival-time draws for every
                     candidate instance), then the best instance is re-evaluated on a fresh, much
                     larger sample before it is reported.

Starts: random draws plus structured starts built from the paper's case parameters
(case, m, k, m2) via verifier.instances.build, each perturbed. Optimizer: random search, then
Nelder-Mead polish from the best starts.

Objectives (Objective(objective=...)):
  "ratio" (default): E[ALG]/v*, the competitive ratio.
  "pbest": P(hire the true best), the robustness notion of Chen and Tang (arXiv 2612.14669) and
           Balkanski et al. (arXiv 2612.13514). Exact for n <= EXACT_MAX_N via exact_dp.
snap > 0 sets a prediction error to exactly zero when |log(vhat_i / v_i)| < snap. Rules that test
v_i = vhat_i exactly (Chen-Tang Algorithms 2-4, TopTwo) behave differently on that measure-zero
set, which a continuous search never hits otherwise. snap only widens the search space; it
carries no information about where the worst case is.

exact_dp(alg, inst): the same exact expectation as evaluate.exact, computed by a memoized
recursion over (interval, remaining candidates, algorithm state) instead of enumerating every
(interval split, order) pair. Needed for rules with many breakpoints (the sentinel thresholds).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .core import Algorithm, Instance, run
from .evaluate import EXACT_MAX_N, exact, monte_carlo

PENALTY = 10.0


# ------------------------------------------------------------------ exact evaluator (memoized)
def _freeze(x):
    if isinstance(x, np.ndarray):
        return ("nd", x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, (set, frozenset)):
        return frozenset(_freeze(v) for v in x)
    if isinstance(x, (int, float, str, bool, type(None), np.integer, np.floating, np.bool_)):
        return x
    return ("obj", id(x))


def _state_key(alg):
    f = getattr(alg, "state_key", None)
    return f() if f is not None else _freeze(vars(alg))


def exact_dp(alg: Algorithm, inst: Instance) -> tuple[float, float]:
    """Exact (E[ALG]/v*, P(hire the best)) over i.i.d. Uniform(0, 1) arrival times (fixed times
    for COSP candidates). Same assumptions as evaluate.exact: the algorithm compares arrival times
    only against its breakpoints and fixed times, and its state after a "no hire" does not depend
    on its coins.

    Recursion. The breakpoints cut [0, 1] into intervals. Entering interval r, the remaining free
    candidates S are i.i.d. uniform on [edge_r, 1]; each lands in interval r independently with
    probability p = len_r / (1 - edge_r), and those that do arrive in uniformly random order.
    A node's value depends only on (r, the candidates still to come, the algorithm's state), so
    nodes are memoized on that key. The state key is alg.state_key() when the plug-in defines it
    (its decision-relevant state), otherwise every attribute of the plug-in. Times passed to the
    plug-in are interior points of the interval, increasing in arrival order.
    Checked against evaluate.exact in tests/test_new_papers.py."""
    if inst.n > 12:
        raise ValueError("exact_dp is meant for small n (<= 12)")
    fixed = alg.fixed_times(inst.vhat)
    bps = alg.breakpoints()
    if bps is None:
        raise ValueError("plug-in declares no breakpoints: no exact evaluator")
    if any(not (0.0 < ti < 1.0) for ti in fixed.values()):
        raise ValueError("fixed times must lie strictly inside (0, 1)")
    cuts = sorted(set([b for b in bps if 0 < b < 1] + list(fixed.values())))
    edges = [0.0] + cuts + [1.0]
    R = len(edges) - 1
    at_edge = {}
    for i, ti in sorted(fixed.items()):
        at_edge.setdefault(edges.index(ti), []).append(i)
    free = frozenset(i for i in range(inst.n) if i not in fixed)
    v, vstar, istar, n = inst.v, inst.v_star, inst.i_star, inst.n
    alg.reset(inst.vhat, inst.dists)
    memo = {}

    def stepped(a, i, t):
        b = copy.deepcopy(a)
        p = float(b.step(int(i), float(t), float(v[i])))
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"{alg.name} returned hire probability {p}")
        return p, b

    # Every node returns (E[value]/v*, P(best), probability mass); the mass is 1 mathematically
    # and dividing by it at the end removes rounding (a rule that always hires the best then
    # evaluates to exactly 1.0, as with evaluate.exact).
    def outcome(p, i, rest):
        return (p * (v[i] / vstar) + (1 - p) * rest[0], p * float(i == istar) + (1 - p) * rest[1],
                p + (1 - p) * rest[2])

    END = (0.0, 0.0, 1.0)

    def F(r, S, a):
        """Enter interval r: first the candidates fixed at edges[r], then interval r itself."""
        if r >= R:
            return END
        key = ("F", r, S, _state_key(a))
        if key not in memo:
            memo[key] = fixed_then_interval(r, tuple(at_edge.get(r, ())), S, a)
        return memo[key]

    def fixed_then_interval(r, pending, S, a):
        if pending:
            i = pending[0]
            p, b = stepped(a, i, edges[r])
            rest = END if p >= 1.0 else fixed_then_interval(r, pending[1:], S, b)
            return outcome(p, i, rest)
        L = edges[r + 1] - edges[r]
        p = 1.0 if r == R - 1 else L / (1.0 - edges[r])
        Sl = sorted(S)
        tot = [0.0, 0.0, 0.0]
        for mask in range(1 << len(Sl)):
            A = frozenset(Sl[k] for k in range(len(Sl)) if mask >> k & 1)
            w = p ** len(A) * (1 - p) ** (len(Sl) - len(A))
            if w == 0.0:
                continue
            val = G(r, A, S - A, a, 0)
            for c in range(3):
                tot[c] += w * val[c]
        return tuple(tot)

    def G(r, A, rest, a, k):
        """Arrivals inside interval r: A still to arrive (uniform order), k already arrived."""
        if not A:
            return F(r + 1, rest, a)
        key = ("G", r, A, rest, k, _state_key(a))
        if key in memo:
            return memo[key]
        t = edges[r] + (edges[r + 1] - edges[r]) * (k + 1) / (n + 1)
        tot = [0.0, 0.0, 0.0]
        for i in sorted(A):
            p, b = stepped(a, i, t)
            nxt = END if p >= 1.0 else G(r, A - {i}, rest, b, k + 1)
            o = outcome(p, i, nxt)
            for c in range(3):
                tot[c] += o[c]
        memo[key] = tuple(x / len(A) for x in tot)
        return memo[key]

    val, pb, mass = F(0, free, alg)
    return val / mass, pb / mass


@dataclass
class SearchResult:
    ratio: float                 # objective value at the best instance (exact or CRN estimate)
    v: np.ndarray
    vhat: np.ndarray
    eps: float
    method: str
    evaluations: int
    runtime_s: float
    recheck: dict = field(default_factory=dict)   # fresh evaluation of the best instance

    def as_dict(self):
        return {"ratio": self.ratio, "eps": self.eps, "v": self.v.tolist(), "vhat": self.vhat.tolist(),
                "method": self.method, "evaluations": self.evaluations, "runtime_s": self.runtime_s,
                **{f"recheck_{k}": v for k, v in self.recheck.items()}}


def decode(x: np.ndarray, n: int, snap: float = 0.0):
    lv = np.clip(x[:n], -12, 12)
    le = np.clip(x[n:], -12, 12)
    if snap > 0:
        le = np.where(np.abs(le) < snap, 0.0, le)
    v = np.exp(lv - lv.max())
    return v, v * np.exp(le)


def encode(v, vhat):
    v, vhat = np.asarray(v, float), np.asarray(vhat, float)
    return np.concatenate([np.log(v / v.max()), np.log(vhat / v)])


OBJECTIVES = ("ratio", "pbest")


class Objective:
    def __init__(self, alg: Algorithm, n: int, eps_lo=0.0, eps_hi=np.inf, mc_samples=4000, seed=0,
                 objective: str = "ratio", snap: float = 0.0, eps_fn=None, exact_fn=None):
        """objective: "ratio" (E[ALG]/v*) or "pbest" (P(hire the best)).
        eps_fn: inst -> error used for the [eps_lo, eps_hi] band (default inst.eps).
        exact_fn: "dp" (exact_dp) or "enum" (evaluate.exact) for n <= EXACT_MAX_N; default "dp"
        for pbest and "enum" for ratio (the original behaviour)."""
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        self.alg, self.n = alg, n
        self.eps_lo, self.eps_hi = eps_lo, eps_hi
        self.objective, self.snap = objective, snap
        self.eps_fn = eps_fn or (lambda inst: inst.eps)
        self.exact_fn = exact_fn or ("dp" if objective == "pbest" else "enum")
        self.calls = 0
        self.use_exact = n <= EXACT_MAX_N
        if not self.use_exact:          # common random numbers: one fixed set of arrival times
            self.times = np.random.default_rng(seed).random((mc_samples, n))

    def ratio(self, v, vhat) -> float:
        """The objective value (ratio or P(best), per self.objective) at (v, vhat)."""
        comps = getattr(self.alg, "components", None)
        if comps is not None:
            return sum(w * self._ratio(a, v, vhat) for a, w in zip(comps, self.alg.weights) if w > 0)
        return self._ratio(self.alg, v, vhat)

    def _ratio(self, alg, v, vhat) -> float:
        inst = Instance(v, vhat)
        if self.use_exact:
            if self.exact_fn == "dp":
                r, pb = exact_dp(alg, inst)
            else:
                e = exact(alg, inst)
                r, pb = e.mean, e.p_best
            return pb if self.objective == "pbest" else r
        fixed = alg.fixed_times(inst.vhat)
        tot = 0.0
        for t in self.times:
            if fixed:
                t = t.copy()
                for i, ti in fixed.items():
                    t[i] = ti
            res = run(alg, inst, t)
            tot += res.hire_probs[inst.i_star] if self.objective == "pbest" else res.expected_value
        if self.objective == "pbest":
            return tot / len(self.times)
        return tot / len(self.times) / inst.v_star

    def __call__(self, x) -> float:
        self.calls += 1
        v, vhat = decode(np.asarray(x, float), self.n, self.snap)
        try:
            inst = Instance(v, vhat)
        except (ValueError, AssertionError):
            return PENALTY
        pen = 0.0
        e = self.eps_fn(inst)
        if e < self.eps_lo:
            pen = 5 * (self.eps_lo - e)
        elif e > self.eps_hi:
            pen = 5 * (e - self.eps_hi)
        try:
            return self.ratio(v, vhat) + pen
        except (ValueError, AssertionError):
            return PENALTY


def structured_starts(n, theta, rng, count):
    """Instances from the paper's case structure, padded/perturbed to n candidates."""
    from .verifier.instances import build
    out = []
    specs = []
    for case in ("C1", "C4", "C5", "C6"):
        for m in range(1, n):
            for ko in range(0, n):
                if case == "C1":
                    specs.append((case, m, 0, m - 1))
                    break
                lo = max(0, m - 1 - ko) if case in ("C4", "C5") else max(0, m - ko)
                hi = m - 1 if case in ("C4", "C5") else m
                for m2 in range(lo, hi + 1):
                    specs.append((case, m, ko, m2))
    rng.shuffle(specs)
    for case, m, ko, m2 in specs:
        try:
            inst = build(case, m, ko, m2, theta)
        except AssertionError:
            continue
        if inst.n > n:
            continue
        v, vh = list(inst.v), list(inst.vhat)
        while len(v) < n:                         # pad with accurate low-value fillers
            val = 1e-3 * (1 + len(v))
            v.append(val); vh.append(val)
        x = encode(v, vh) + rng.normal(0, 0.05, 2 * n)
        out.append(x)
        if len(out) >= count:
            break
    return out


def search(alg: Algorithm, n: int, *, eps_lo=0.0, eps_hi=np.inf, theta=None, n_random=400,
           n_structured=60, n_polish=8, maxiter=600, seed=0, mc_samples=4000,
           recheck_samples=200_000, objective: str = "ratio", snap: float = 0.0,
           eps_fn=None, exact_fn=None) -> SearchResult:
    """Minimize the objective ("ratio" or "pbest") over instances of size n. For "pbest" the
    reported .ratio and recheck["ratio"] are P(hire the best)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    obj = Objective(alg, n, eps_lo, eps_hi, mc_samples, seed, objective=objective, snap=snap,
                    eps_fn=eps_fn, exact_fn=exact_fn)
    starts = [rng.normal(0, 1.5, 2 * n) * np.r_[np.ones(n), 0.6 * np.ones(n)] for _ in range(n_random)]
    if theta is not None:
        starts += structured_starts(n, theta, rng, n_structured)
    scored = sorted(((obj(x), i) for i, x in enumerate(starts)))
    best_f, best_x = math.inf, None
    for f0, i in scored[:n_polish]:
        res = minimize(obj, starts[i], method="Nelder-Mead",
                       options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-9, "adaptive": True})
        if res.fun < best_f:
            best_f, best_x = float(res.fun), res.x
    v, vhat = decode(best_x, n, snap)
    inst = Instance(v, vhat)
    out = SearchResult(best_f, v, vhat, inst.eps, f"random+structured starts, Nelder-Mead ({objective})",
                       obj.calls, time.perf_counter() - t0)
    if obj.use_exact:
        out.recheck = {"method": "exact", "ratio": obj.ratio(v, vhat)}
    elif getattr(alg, "components", None) is not None:
        out.recheck = {"method": "CRN MC (mixture)", "ratio": obj.ratio(v, vhat)}
    else:
        e = monte_carlo(alg, inst, recheck_samples, seed + 10_000)
        if objective == "pbest":
            p = e.p_best
            half = 1.96 * math.sqrt(max(p * (1 - p), 0.0) / recheck_samples)
            out.recheck = {"method": f"fresh MC {recheck_samples}", "ratio": p, "lo": p - half,
                           "hi": p + half}
        else:
            out.recheck = {"method": f"fresh MC {recheck_samples}", "ratio": e.mean, "lo": e.lo, "hi": e.hi}
    return out
