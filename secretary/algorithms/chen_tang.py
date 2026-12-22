"""Chen and Tang, "Secretary with Predictions: Optimal Robustness under Perfect Consistency",
arXiv 2612.14669 (v1, 8 Dec 2026). Six plug-ins, all in the continuous-time random-order model
except the two deterministic ones, which use arrival positions.

Notation (Section 2): candidates are relabeled so vhat_1 > vhat_2 > ...; "candidate 1" is the
top-predicted candidate and "candidate 2" the second. In this code they are self.c1 and self.c2
(indices into the instance). A record is an arrival larger than every earlier arrival (the first
arrival is a record). Values are distinct (secretary.core.Instance), so the paper's tie rule
(smaller label wins) never matters for records; equality tests v = vhat are exact float tests.

  ChenTangTwo            Algorithm 2, Section 4.1, Theorem 4.1: perfectly consistent,
                         P(hire the best) >= S* ~ 0.306 on every instance.
  ChenTangTwoSmooth      Algorithm 5, Appendix E.1, Theorem E.3 (= Theorem 2.5, k >= 2):
                         E[ALG]/OPT >= max{(1 - eps_2)/(1 + eps_2), S*}.
  ChenTangSingle         Algorithm 3, Section 5.1, Theorem 5.1: one prediction, perfectly
                         consistent, P(hire the best) >= W* = (1 + e^-2)/4 ~ 0.284.
  ChenTangSingleSmooth   Algorithm 6, Appendix F.1, Theorem F.1 (= Theorem 2.5, k = 1):
                         E[ALG]/OPT >= max{(1 - eps_1)/(1 + eps_1), W*}.
  ChenTangDeterministic  Algorithm 4, Section 6.1, Theorem 2.7: deterministic, positions,
                         P(hire the best) >= 0.25 for every n.
  ChenTangDeterministicSmooth  Section 6.3, Theorem 2.8: E[ALG]/OPT >= max{0.25,
                         (1 - eps_1)/(1 + eps_1)}.

Sentinel thresholds (used in the Large state of Algorithms 2 and 5): the paper does not print
the exact optimal sequence tau*. Appendix B.1 prints a policy (20 thresholds, then 0.2) and
proves min_m p_m >= p_1 > 0.30607644159 for it (Proposition B.1). Theorem 4.1's proof only uses
p_m(tau) >= r for every m, so this certified policy is what we run (results/new_papers/AUDIT.md,
item CT-2). S_STAR below is that certified lower bound, and it is also the r of Appendix E.

sentinel_success(m, taus, tail) evaluates p_m(tau) (eq. (8); equivalently Balkanski et al.,
Lemma 46) by a numerically stable recursion, for any threshold sequence.
"""
from __future__ import annotations

import copy

import math
from typing import Optional, Sequence

import numpy as np
from scipy import stats

from ..core import Algorithm

# Appendix B.1, first twenty thresholds; tau_j = 0.2 for j > 20.
SENTINEL_TAUS = (
    0.217598004093, 0.222831013806, 0.169629111069, 0.231071469994, 0.191952134955,
    0.169992418080, 0.188865873570, 0.212903804097, 0.200842443307, 0.152645158485,
    0.155874307361, 0.171419605390, 0.191695719794, 0.214106612222, 0.237192648502,
    0.259299851648, 0.275940965566, 0.150041349591, 0.150127445785, 0.150010234658,
)
SENTINEL_TAIL = 0.2
#: Proposition B.1: 0.30607644159 < S* < 0.30607644165. We use the certified lower end.
S_STAR = 0.30607644159
#: Theorem 5.1: optimal single-prediction robustness.
W_STAR = (1.0 + math.exp(-2.0)) / 4.0
C_CUT = math.sqrt(2.0) - 1.0                  # Section 4.1, c = sqrt(2) - 1


def _consistency(e: float) -> float:
    return (1.0 - e) / (1.0 + e)


def tau_at(q: int, taus: Sequence[float] = SENTINEL_TAUS, tail: float = SENTINEL_TAIL) -> float:
    """1-based threshold tau_q (the q-th large arrival uses tau_q)."""
    return taus[q - 1] if q <= len(taus) else tail


def sentinel_success(m: int, taus: Sequence[float] = SENTINEL_TAUS, tail: float = SENTINEL_TAIL,
                     grid: int = 40001) -> float:
    """p_m(tau): probability that the threshold policy (accept the j-th candidate if it is a
    record and arrives at or after tau_j) selects the best of m candidates AND the independent
    uniform sentinel arrives after the first candidate (Chen and Tang eq. (8); Balkanski et al.,
    Lemma 46, S_m(tau_H)).

    Recursion (Balkanski et al. Lemma 46, divided by u^(j-1) for stability):
      e_1(u) = 1 - u,
      e_{j+1}(u) = u^-j int_0^u (j - 1{s >= tau_j}) s^(j-1) e_j(s) ds,
      p_m = sum_j int_{tau_j}^1 C(m-1, j-1) u^(j-1) (1-u)^(m-j) e_j(u) du.
    e_j(u) = E[(1 - t_first) 1{first j-1 rejected} | j-th candidate at u] lies in [0, 1].
    Below u0 = min(tau) every candidate is rejected, so e_j(u) = 1 - u/j exactly there; the grid
    starts at u0 with that exact value. Trapezoid rule on a grid that contains every threshold.
    """
    if m < 1:
        raise ValueError("m >= 1")
    th = [tau_at(j, taus, tail) for j in range(1, m + 1)]
    u0 = min(th)
    base = np.linspace(u0, 1.0, grid)
    u = np.unique(np.r_[base, [x for x in th if x > u0]])
    du = np.diff(u)
    e = 1.0 - u                                            # e_1
    total = 0.0
    for j in range(1, m + 1):
        w = stats.binom.pmf(j - 1, m - 1, u)              # C(m-1,j-1) u^(j-1) (1-u)^(m-j)
        f = np.where(u >= th[j - 1], w * e, 0.0)
        # the integrand jumps at tau_j; the grid contains tau_j, so split the trapezoid there
        total += float(np.sum(0.5 * (f[:-1] + f[1:]) * du * (u[:-1] >= th[j - 1])))
        if j == m:
            break
        # e_{j+1}(u) = [u0^j e_{j+1}(u0) + int_{u0}^u (j - 1{s>=tau_j}) s^(j-1) e_j(s) ds] / u^j.
        # tau_j is a grid point, so the indicator is constant on each grid interval [u_k, u_k+1).
        ind = (u[:-1] >= th[j - 1])
        left = (j - ind) * u[:-1] ** (j - 1) * e[:-1]
        right = (j - ind) * u[1:] ** (j - 1) * e[1:]
        F = u0 ** j * (1.0 - u0 / (j + 1)) + np.r_[0.0, np.cumsum(0.5 * (left + right) * du)]
        e = F / u ** j
    return total


class _ChenTangBase(Algorithm):
    can_switch = True
    consistent = True

    def __deepcopy__(self, memo):
        """All run state is immutable (numbers, strings, None); vhat is never mutated. A shallow
        copy is therefore a full copy (used by adversary.exact_dp to branch on a history)."""
        return copy.copy(self)

    def params(self):
        return {}

    def switch_info(self):
        return (self.t_switch is not None, self.t_switch, self.trigger)

    def _note_switch(self, i, t):
        if self.t_switch is None:
            self.t_switch, self.trigger = t, i


# ----------------------------------------------------------------------------- Algorithm 2
class ChenTangTwo(_ChenTangBase):
    """Algorithm 2 (Section 4.1), Theorem 4.1: perfectly consistent, P(hire the best) >= S*.

    Uses only vhat_1, vhat_2 and the identities of candidates 1 and 2 (Theorem 2.2, k >= 2).
      good:   v_i = vhat_i for i in {1, 2};  v_i <= vhat_2 for i >= 3.   bad otherwise.
      large:  v_i > vhat_1.      c = sqrt(2) - 1.     state starts at Wait.
      line 4-5   if v_i > vhat_1: state <- Large                (priority in every state)
      line 6-7   elif state = Wait and i is bad: state <- Recovery
      line 8-10  if state = Wait and i = 1: accept
      line 11-13 elif Recovery: accept iff record and (t >= c or (i = 2 and v_2 = vhat_2))   (14)
      line 14-18 elif Large: if v_i > vhat_1: q <- q + 1; accept iff record and t >= tau*_q
    The arrival that triggers a state is processed in the new state at once (text, Section 4.1).
    For n = 1 the only candidate is accepted (k >= 2 needs n >= 2).
    """
    name = "chen_tang_two"

    def __init__(self, taus: Sequence[float] = SENTINEL_TAUS, tail: float = SENTINEL_TAIL,
                 c: float = C_CUT, name: Optional[str] = None):
        self.taus, self.tail, self.c = tuple(taus), tail, c
        if name:
            self.name = name
        self.pbest_robustness = S_STAR

    def params(self):
        return {"c": self.c, "taus": "Appendix B.1 (20 values, then 0.2)"}

    def claimed_bound(self, inst):
        return S_STAR

    def fixed_times(self, vhat):
        self._n = len(vhat)           # lets breakpoints() list only the reachable thresholds
        return {}

    def breakpoints(self):
        n = getattr(self, "_n", None)
        qmax = len(self.taus) + 1 if n is None else n
        return sorted({self.c} | {tau_at(q, self.taus, self.tail) for q in range(1, qmax + 1)})

    def reset(self, vhat, dists=None):
        self.vhat = np.asarray(vhat, float)
        self.n = len(self.vhat)
        order = np.argsort(-self.vhat, kind="stable")
        self.c1 = int(order[0])
        self.c2 = int(order[1]) if self.n > 1 else -1
        self.state, self.q, self.seen = "wait", 0, -np.inf
        self.t_switch, self.trigger = None, None

    def state_key(self):
        return (self.state, self.q, self.seen)

    def is_bad(self, i, v):
        if i == self.c1 or i == self.c2:
            return v != self.vhat[i]
        return v > self.vhat[self.c2]

    def step(self, i, t, v):
        if self.n == 1:
            return 1.0
        record = v > self.seen
        self.seen = max(self.seen, v)
        large = v > self.vhat[self.c1]
        if large:
            if self.state != "large":
                self._note_switch(i, t)
            self.state = "large"
        elif self.state == "wait" and self.is_bad(i, v):
            self.state = "recovery"
            self._note_switch(i, t)
        if self.state == "wait":
            return 1.0 if i == self.c1 else 0.0
        if self.state == "recovery":
            early = (i == self.c2 and v == self.vhat[self.c2])
            return 1.0 if record and (t >= self.c or early) else 0.0
        # Large
        if large:
            self.q += 1
            return 1.0 if record and t >= tau_at(self.q, self.taus, self.tail) else 0.0
        return 0.0


# ----------------------------------------------------------------------------- Algorithm 5
class ChenTangTwoSmooth(ChenTangTwo):
    """Algorithm 5 (Appendix E.1), Theorem E.3: E[ALG]/OPT >= max{(1 - eps_2)/(1 + eps_2), S*}
    without knowing eps_2 (eps_k from Definition 2.4, secretary.core.Instance.eps_k).

      r = S*, theta = (1 - r)/(1 + r), L_j = vhat_j/(1 + theta), U_j = vhat_j/(1 - theta)  (34)
      good:  candidate 1 in [L1, U1], candidate 2 in [L2, U2], every other in (0, U2]   (Table 3)
      large: v_i > U1.     c = sqrt(2) - 1.
      line 6-9   if v_i > U1: Large; elif Wait and bad: Recovery
      line 10-12 Wait and i = 1: accept
      line 13-15 Recovery: accept iff record and (t >= c or (seen1 and v_i >= L2))       (36)
      line 16-20 Large: if v_i > U1: q += 1; accept iff record and t >= tau*_q
      line 21-22 seen1 <- true after candidate 1 has been processed (so candidate 1 itself is
                 eligible only from c on, as the text says).
    r is the certified lower bound 0.30607644159 (AUDIT.md item CT-3).
    No P(hire the best) guarantee is claimed: a normal candidate 1 is accepted even when it is
    not the best.
    """
    name = "chen_tang_two_smooth"

    def __init__(self, taus=SENTINEL_TAUS, tail=SENTINEL_TAIL, c=C_CUT, r=S_STAR, name=None):
        super().__init__(taus, tail, c, name)
        self.r = r
        self.theta = (1.0 - r) / (1.0 + r)
        self.pbest_robustness = None

    def params(self):
        return {"c": self.c, "r": self.r, "theta": self.theta, "taus": "Appendix B.1"}

    def claimed_bound(self, inst):
        return max(self.r, _consistency(inst.eps_k(2)))

    def reset(self, vhat, dists=None):
        super().reset(vhat, dists)
        th = self.theta
        self.L1, self.U1 = self.vhat[self.c1] / (1 + th), self.vhat[self.c1] / (1 - th)
        if self.n > 1:
            self.L2, self.U2 = self.vhat[self.c2] / (1 + th), self.vhat[self.c2] / (1 - th)
        self.seen1 = False

    def state_key(self):
        return (self.state, self.q, self.seen, self.seen1)

    def is_bad(self, i, v):
        if i == self.c1:
            return not (self.L1 <= v <= self.U1)
        if i == self.c2:
            return not (self.L2 <= v <= self.U2)
        return v > self.U2

    def step(self, i, t, v):
        if self.n == 1:
            return 1.0
        record = v > self.seen
        self.seen = max(self.seen, v)
        large = v > self.U1
        if large:
            if self.state != "large":
                self._note_switch(i, t)
            self.state = "large"
        elif self.state == "wait" and self.is_bad(i, v):
            self.state = "recovery"
            self._note_switch(i, t)
        p = 0.0
        if self.state == "wait":
            p = 1.0 if i == self.c1 else 0.0
        elif self.state == "recovery":
            p = 1.0 if record and (t >= self.c or (self.seen1 and v >= self.L2)) else 0.0
        elif large:
            self.q += 1
            p = 1.0 if record and t >= tau_at(self.q, self.taus, self.tail) else 0.0
        if i == self.c1:
            self.seen1 = True
        return p


# ----------------------------------------------------------------------------- Algorithm 3
class ChenTangSingle(_ChenTangBase):
    """Algorithm 3 (Section 5.1), Theorem 5.1: uses only candidate 1 and M = vhat_1; perfectly
    consistent, P(hire the best) >= W* = (1 + e^-2)/4.

      a = 1/e, b = 1/2, d = 6/25.
      line 1-2   n = 1: accept the only arrival
      line 6-9   if v_i > M: Large; elif Wait and i = 1 and v_1 < M: Recovery
      line 10-12 Wait and i = 1: accept       (then v_1 = M)
      line 13-15 Recovery: accept iff record and ((i = 1 and t >= b) or (i != 1 and t >= a))
      line 16-18 Large: accept iff record and t >= d
    """
    name = "chen_tang_single"

    def __init__(self, a: float = 1 / math.e, b: float = 0.5, d: float = 6 / 25, name=None):
        self.a, self.b, self.d = a, b, d
        if name:
            self.name = name
        self.pbest_robustness = W_STAR

    def params(self):
        return {"a": self.a, "b": self.b, "d": self.d}

    def claimed_bound(self, inst):
        return W_STAR

    def breakpoints(self):
        return sorted({self.a, self.b, self.d})

    def reset(self, vhat, dists=None):
        self.vhat = np.asarray(vhat, float)
        self.n = len(self.vhat)
        self.c1 = int(np.argmax(self.vhat))
        self.M = float(self.vhat[self.c1])
        self.state, self.seen = "wait", -np.inf
        self.t_switch, self.trigger = None, None

    def state_key(self):
        return (self.state, self.seen)

    def step(self, i, t, v):
        if self.n == 1:
            return 1.0
        record = v > self.seen
        self.seen = max(self.seen, v)
        if v > self.M:
            if self.state != "large":
                self._note_switch(i, t)
            self.state = "large"
        elif self.state == "wait" and i == self.c1 and v < self.M:
            self.state = "recovery"
            self._note_switch(i, t)
        if self.state == "wait":
            return 1.0 if i == self.c1 else 0.0
        if self.state == "recovery":
            ok = (i == self.c1 and t >= self.b) or (i != self.c1 and t >= self.a)
            return 1.0 if record and ok else 0.0
        return 1.0 if record and t >= self.d else 0.0


# ----------------------------------------------------------------------------- Algorithm 6
class ChenTangSingleSmooth(ChenTangSingle):
    """Algorithm 6 (Appendix F.1), Theorem F.1: E[ALG]/OPT >= max{(1 - eps_1)/(1 + eps_1), W*}
    without knowing eps_1. r = W*, theta = (1 - r)/(1 + r), L1 = vhat_1/(1 + theta),
    U1 = vhat_1/(1 - theta), a, b, d as in Algorithm 3 (49). Implemented exactly as listed:
      line 5-6   i = 1, L1 <= v_1 <= U1 and no earlier value exceeds U1: accept
      line 7-13  if record: v_i > U1 and t >= d: accept; elif i = 1 and t >= b: accept;
                 elif candidate 1 arrived earlier and t >= a: accept
    No P(hire the best) guarantee is claimed.
    """
    name = "chen_tang_single_smooth"

    def __init__(self, a=1 / math.e, b=0.5, d=6 / 25, r=W_STAR, name=None):
        super().__init__(a, b, d, name)
        self.r = r
        self.theta = (1.0 - r) / (1.0 + r)
        self.pbest_robustness = None

    def params(self):
        return {"a": self.a, "b": self.b, "d": self.d, "r": self.r, "theta": self.theta}

    def claimed_bound(self, inst):
        return max(self.r, _consistency(inst.eps_k(1)))

    def reset(self, vhat, dists=None):
        super().reset(vhat, dists)
        self.L1 = self.M / (1 + self.theta)
        self.U1 = self.M / (1 - self.theta)
        self.seen1, self.any_large = False, False

    def state_key(self):
        return (self.seen, self.seen1, self.any_large)

    def step(self, i, t, v):
        if self.n == 1:
            return 1.0
        record = v > self.seen
        prior_large = self.any_large
        self.seen = max(self.seen, v)
        if v > self.U1:
            self.any_large = True
        p = 0.0
        if i == self.c1 and self.L1 <= v <= self.U1 and not prior_large:
            p = 1.0
        elif record:
            if v > self.U1 and t >= self.d:
                p = 1.0
            elif i == self.c1 and t >= self.b:
                p = 1.0
            elif self.seen1 and t >= self.a:
                p = 1.0
        # switch bookkeeping (not part of the rule): leaving "trust candidate 1"
        if self.t_switch is None and (v > self.U1 or (i == self.c1 and v < self.L1)):
            self._note_switch(i, t)
        if i == self.c1:
            self.seen1 = True
        return p


# ----------------------------------------------------------------------------- Algorithm 4
def det_cutoffs(n: int) -> tuple[int, int]:
    """(h, s) from eq. (22): h = floor(n/2), s = max{j in {0..n-1}: 2(n-j)(n-j-1) >= n(n-1)}.
    Positions are 1-based and a rule with cutoff h accepts at positions j > h (AUDIT.md CT-1)."""
    h = n // 2
    s = max(j for j in range(n) if 2 * (n - j) * (n - j - 1) >= n * (n - 1))
    return h, s


class ChenTangDeterministic(_ChenTangBase):
    """Algorithm 4 (Section 6.1), Theorem 2.7: deterministic, uses only candidate 1 and
    M = vhat_1, perfectly consistent, P(hire the best) >= 0.25 for every n.

    Works on arrival POSITIONS j = 1..n (1-based), not times; h, s from eq. (22) (det_cutoffs).
      line 1-2   n = 1: accept
      line 7-10  if v_i > M: Large; elif Wait and i = 1 and v_1 < M: Recovery
      line 11-13 Wait and i = 1: accept
      line 14-16 Recovery: accept iff record and j > h
      line 17-19 Large:    accept iff record and j > s
    breakpoints() is empty: the rule never compares arrival times.
    """
    name = "chen_tang_deterministic"

    def __init__(self, name=None):
        if name:
            self.name = name
        self.pbest_robustness = 0.25

    def claimed_bound(self, inst):
        return 0.25

    def breakpoints(self):
        return []

    def reset(self, vhat, dists=None):
        self.vhat = np.asarray(vhat, float)
        self.n = len(self.vhat)
        self.c1 = int(np.argmax(self.vhat))
        self.M = float(self.vhat[self.c1])
        self.h, self.s = det_cutoffs(self.n) if self.n >= 2 else (0, 0)
        self.state, self.seen, self.pos = "wait", -np.inf, 0
        self.t_switch, self.trigger = None, None

    def params(self):
        return {"h": "floor(n/2)", "s": "eq. (22)"}

    def state_key(self):
        return (self.state, self.seen, self.pos)

    def _thresholds(self, v):
        return v > self.M, v < self.M, v == self.M

    def step(self, i, t, v):
        if self.n == 1:
            return 1.0
        self.pos += 1
        record = v > self.seen
        self.seen = max(self.seen, v)
        large, low, _ = self._thresholds(v)
        if large:
            if self.state != "large":
                self._note_switch(i, t)
            self.state = "large"
        elif self.state == "wait" and i == self.c1 and low:
            self.state = "recovery"
            self._note_switch(i, t)
        if self.state == "wait":
            return 1.0 if i == self.c1 else 0.0
        if self.state == "recovery":
            return 1.0 if record and self.pos > self.h else 0.0
        return 1.0 if record and self.pos > self.s else 0.0


class ChenTangDeterministicSmooth(ChenTangDeterministic):
    """Section 6.3, Theorem 2.8: theta = 3/5, L1 = 5M/8, U1 = 5M/2 (26). Large means v > U1;
    in Wait accept candidate 1 if v_1 in [L1, U1], enter Recovery if v_1 < L1; same h, s.
    E[ALG]/OPT >= max{0.25, (1 - eps_1)/(1 + eps_1)} without knowing eps_1. No P(best) claim."""
    name = "chen_tang_deterministic_smooth"

    def __init__(self, name=None):
        super().__init__(name)
        self.theta = 0.6
        self.pbest_robustness = None

    def claimed_bound(self, inst):
        return max(0.25, _consistency(inst.eps_k(1)))

    def reset(self, vhat, dists=None):
        super().reset(vhat, dists)
        self.L1, self.U1 = self.M / (1 + self.theta), self.M / (1 - self.theta)

    def _thresholds(self, v):
        return v > self.U1, v < self.L1, None
