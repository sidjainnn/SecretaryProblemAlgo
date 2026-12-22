"""Karisani, Daneshvaramoli, Beyhaghi, Hajiesmaili, Musco, "The Secretary Problem with
Predictions and a Chosen Order", arXiv 2601.07482, Algorithm 1.

Line by line:
  5-7   if |1 - vhat_i/v_i| > theta and mode = Prediction: mode <- Secretary, t_M <- t_i
  8-9   if mode = Prediction and i = ihat: hire i
  10    elif mode = Secretary and t_i > tau and v_i > max{v_j : t_j < t_i}:
  11-12     if i = ihat and t_i = t_M: hire with probability gamma
  13-14     elif i = ihat: hire with probability delta
  15-16     else: hire
The switch uses the strict inequality ">" as in line 5 and in the definition of M.
"t_i = t_M" is implemented as "i is the candidate that triggered the switch".

Theorem 1 (COSP): theta=0.58, tau=0.37, beta=0.64, gamma=0.27, delta=0.46, ihat fixed at
time beta, all others Unif(0, 1). Claimed ratio max{0.262, (1-eps)/(1+eps)}.
Theorem 2 (ROSP): theta=0.63, tau=0.33, gamma=0.34, delta=0.66, all times Unif(0, 1).
Claimed ratio max{0.221, (1-eps)/(1+eps)}.
"""
import numpy as np

from ..core import Algorithm


class Karisani(Algorithm):
    can_switch = True

    def __init__(self, theta, tau, gamma, delta, beta=None, name=None, force_secretary=False):
        """force_secretary=True is an ablation (Task 1), not the paper's algorithm: the algorithm
        starts in secretary mode at time 0 and never trusts the predictions (î still gets the
        delta coin, since no candidate triggered a switch)."""
        self.theta, self.tau, self.gamma, self.delta, self.beta = theta, tau, gamma, delta, beta
        self.force_secretary = force_secretary
        self.consistent = not force_secretary
        default = "karisani_cosp" if beta is not None else "karisani_rosp"
        self.name = name or (default + ("_forced_secretary" if force_secretary else ""))

    @classmethod
    def cosp(cls):
        return cls(theta=0.58, tau=0.37, gamma=0.27, delta=0.46, beta=0.64, name="karisani_cosp")

    @classmethod
    def rosp(cls):
        return cls(theta=0.63, tau=0.33, gamma=0.34, delta=0.66, name="karisani_rosp")

    def params(self):
        d = {"theta": self.theta, "tau": self.tau, "gamma": self.gamma, "delta": self.delta}
        if self.beta is not None:
            d["beta"] = self.beta
        if self.force_secretary:
            d["force_secretary"] = True
        return d

    def fixed_times(self, vhat):
        if self.beta is None:
            return {}
        return {int(np.argmax(vhat)): self.beta}

    def breakpoints(self):
        return [self.tau]

    def reset(self, vhat, dists=None):
        self.vhat = np.asarray(vhat, dtype=float)
        self.ihat = int(np.argmax(self.vhat))
        self.secretary = self.force_secretary
        self.t_M = 0.0 if self.force_secretary else None
        self.trigger = None
        self.seen = -np.inf

    def step(self, i, t, v):
        if not self.secretary and abs(1.0 - self.vhat[i] / v) > self.theta:
            self.secretary, self.t_M, self.trigger = True, t, i
        if not self.secretary and i == self.ihat:
            p = 1.0
        elif self.secretary and t > self.tau and v > self.seen:
            if i == self.ihat:
                p = self.gamma if i == self.trigger else self.delta
            else:
                p = 1.0
        else:
            p = 0.0
        self.seen = max(self.seen, v)
        return p

    def switch_info(self):
        return (self.secretary, self.t_M, self.trigger)
