"""Dynkin's rule in the continuous-time model: ignore arrivals before tau, then hire the first
candidate whose value beats everyone seen so far (Fujii and Yoshida, Section 3)."""
import math

import numpy as np

from ..core import Algorithm


class Dynkin(Algorithm):
    def __init__(self, tau: float = 1 / math.e):
        self.tau = tau
        self.name = "dynkin"

    def params(self):
        return {"tau": self.tau}

    def breakpoints(self):
        return [self.tau]

    def reset(self, vhat, dists=None):
        self.seen = -np.inf

    def step(self, i, t, v):
        p = 1.0 if (t > self.tau and v > self.seen) else 0.0
        self.seen = max(self.seen, v)
        return p
