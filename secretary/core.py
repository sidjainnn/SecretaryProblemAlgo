"""Core objects: problem instances, the algorithm interface, arrival times and single runs.

Model (Karisani et al., arXiv 2601.07482, Section 2; Fujii and Yoshida, arXiv 2306.08340,
Section 2): n candidates, true values v_i > 0, predictions vhat_i > 0 known up front.
Candidate i arrives at time t_i in [0, 1]; in ROSP every t_i ~ Unif(0, 1), in COSP the
algorithm may fix some arrival times. Hire at most one, immediately and irrevocably.
Objective: expected value of the hired candidate (value maximization).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


@dataclass
class Instance:
    """One problem instance.

    v, vhat: true values and predictions (positive, all distinct, as both papers assume).
    dists: optional list of per-candidate value distributions (scipy frozen, continuous),
        used only by distribution-aware algorithms (prophet). Learning-augmented algorithms
        never see them.
    dist_source: required when dists is given; says where the distributions came from.
    name: label for reports (generator name and parameters).
    """
    v: np.ndarray
    vhat: np.ndarray
    dists: Optional[Sequence] = None
    dist_source: Optional[str] = None
    name: str = ""

    def __post_init__(self):
        self.v = np.asarray(self.v, dtype=float)
        self.vhat = np.asarray(self.vhat, dtype=float)
        if self.v.ndim != 1 or self.v.shape != self.vhat.shape or len(self.v) < 1:
            raise ValueError("v and vhat must be 1-d arrays of equal positive length")
        if not (np.all(np.isfinite(self.v)) and np.all(np.isfinite(self.vhat))):
            raise ValueError("values and predictions must be finite")
        if np.any(self.v <= 0) or np.any(self.vhat <= 0):
            raise ValueError("values and predictions must be strictly positive")
        if len(np.unique(self.v)) != len(self.v):
            raise ValueError("true values must be distinct (papers assume no ties)")
        if len(np.unique(self.vhat)) != len(self.vhat):
            raise ValueError("predictions must be distinct (papers assume no ties)")
        if self.dists is not None:
            if len(self.dists) != len(self.v):
                raise ValueError("need one distribution per candidate")
            if not self.dist_source:
                raise ValueError("dist_source is required when distributions are given")

    @property
    def n(self) -> int:
        return len(self.v)

    @property
    def i_hat(self) -> int:
        """Top-predicted candidate."""
        return int(np.argmax(self.vhat))

    @property
    def i_star(self) -> int:
        """True best candidate."""
        return int(np.argmax(self.v))

    @property
    def v_star(self) -> float:
        return float(self.v.max())

    @property
    def errors(self) -> np.ndarray:
        """Per-candidate multiplicative error |1 - vhat_i / v_i|."""
        return np.abs(1.0 - self.vhat / self.v)

    @property
    def eps(self) -> float:
        """eps = max_i |1 - vhat_i / v_i| (both papers)."""
        return float(self.errors.max())

    @property
    def eps_refined(self) -> float:
        """Fujii-Yoshida Section 6.1: max{1 - vhat(ihat)/v(i*), vhat(ihat)/v(ihat) - 1}."""
        vh = self.vhat[self.i_hat]
        return float(max(1.0 - vh / self.v_star, vh / self.v[self.i_hat] - 1.0))

    def top_predicted(self, k: int) -> np.ndarray:
        """Indices of the k largest predictions, largest first (predictions are distinct, so
        Chen and Tang's arbitrary tie-breaking never arises)."""
        return np.argsort(-self.vhat, kind="stable")[:max(0, min(k, self.n))]

    def eps_k(self, k: int) -> float:
        """Chen and Tang (arXiv 2612.14669), Definition 2.4, eq. (2): the error of the top-k
        predictions,
            eps_k = max{ max_{i <= k} |1 - vhat_i / v_i|,  max_{i > k} (1 - vhat_k / v_i)_+ },
        where candidates are relabeled so vhat_1 > vhat_2 > ..., x_+ = max{x, 0} and a maximum
        over an empty set is 0. The first term is the error of the supplied values; the second is
        how far an unpredicted candidate rises above the smallest supplied prediction.
        eps_k = 0 exactly when the top-k predictions are correct (Definition 2.1).
        Special cases: eps_n = eps (eq. (4)); eps_1 = eps_refined (eq. (3), the Fujii-Yoshida
        Section 6.1 error); eps_d <= eps_k for d <= k (Proposition 2.6).
        k larger than n is treated as k = n."""
        if k < 1:
            raise ValueError("eps_k needs k >= 1")
        order = np.argsort(-self.vhat, kind="stable")
        k = min(k, self.n)
        top, rest = order[:k], order[k:]
        supplied = float(np.max(np.abs(1.0 - self.vhat[top] / self.v[top])))
        if len(rest) == 0:
            return supplied
        rise = float(np.max(1.0 - self.vhat[order[k - 1]] / self.v[rest]))
        return max(supplied, rise, 0.0)


class Algorithm:
    """Plug-in interface.

    Lifecycle for one run: reset(vhat, dists) once, then step(i, t, v) for each candidate in
    increasing arrival time. step returns the probability of hiring candidate i given that
    nobody has been hired yet.

    Contract: the algorithm's state after a "no hire" must not depend on its own coin flips.
    Then the evaluator computes E[value] = sum_i P(not hired before i) * p_i * v_i exactly,
    with no sampling of coins.
    """
    name: str = "algorithm"
    can_switch: bool = False
    #: theta used for the switch-log field trigger_could_beat_ihat (None if no switching)
    theta: Optional[float] = None
    #: True if the source claims ratio 1 at eps = 0 (gate 4 applies)
    consistent: bool = False
    #: for distribution-based algorithms: the claimed E[ALG]/E[max] guarantee (None otherwise)
    stochastic_guarantee: Optional[float] = None
    #: claimed robustness in the probability sense: P(hire the true best) >= this on EVERY
    #: instance (gate PBR). None if the source makes no such claim.
    pbest_robustness: Optional[float] = None

    def params(self) -> dict:
        return {}

    def fixed_times(self, vhat: np.ndarray) -> dict:
        """COSP: {candidate index: arrival time} for candidates whose time the algorithm sets.
        Empty for ROSP."""
        return {}

    def breakpoints(self) -> list:
        """Every time in (0, 1) that the algorithm compares arrival times against (other than
        fixed arrival times). The exact evaluator relies on this list being complete."""
        return []

    def reset(self, vhat: np.ndarray, dists=None) -> None:
        raise NotImplementedError

    def step(self, i: int, t: float, v: float) -> float:
        raise NotImplementedError

    # switch bookkeeping, filled by switching algorithms during a run
    def switch_info(self) -> tuple:
        """(switched, t_switch, trigger_idx); trigger_idx is None if no switch."""
        return (False, None, None)


@dataclass
class RunResult:
    expected_value: float
    hire_probs: np.ndarray          # P(candidate i is hired), sums to <= 1
    switched: bool = False
    t_switch: Optional[float] = None
    trigger_idx: Optional[int] = None
    order: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))


def sample_times(alg: Algorithm, inst: Instance, rng: np.random.Generator) -> np.ndarray:
    """ROSP times Unif(0, 1) for every candidate, except those the algorithm fixes (COSP)."""
    t = rng.random(inst.n)
    for i, ti in alg.fixed_times(inst.vhat).items():
        t[i] = ti
    return t


def run(alg: Algorithm, inst: Instance, times: np.ndarray) -> RunResult:
    """Run one algorithm on one instance with given arrival times. Coin flips are handled as
    exact expectations (see the Algorithm contract)."""
    order = np.argsort(times, kind="stable")
    alg.reset(inst.vhat, inst.dists)
    alive = 1.0
    ev = 0.0
    hire = np.zeros(inst.n)
    for i in order:
        p = float(alg.step(int(i), float(times[i]), float(inst.v[i])))
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"{alg.name} returned hire probability {p}")
        hire[i] = alive * p
        ev += alive * p * inst.v[i]
        alive *= (1.0 - p)
        if alive <= 0.0:
            break
    sw, ts, trig = alg.switch_info()
    return RunResult(ev, hire, bool(sw), ts, trig, order)
