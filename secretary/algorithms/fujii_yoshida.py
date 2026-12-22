"""Fujii and Yoshida, "The Secretary Problem with Predictions", arXiv 2306.08340.

FujiiYoshida: Algorithm 1 ("Learned Dynkin"), Theorem 1: theta=0.646, tau=0.313,
    claimed max{0.215, (1-eps)/(1+eps)} with eps = max_i |1 - vhat_i/v_i|.
      4-5  if |1 - vhat(i)/v(i)| > theta: mode <- Secretary
      6-7  if mode = Prediction and i = ihat: hire i
      8-9  if mode = Secretary and t_i > tau and i is the best so far: hire i

FujiiYoshidaRefined: Section 6.1. Same algorithm, but the switch condition (line 4) becomes
      1 - vhat(ihat)/v(i) >= theta   or   (i = ihat and vhat(ihat)/v(ihat) - 1 >= theta)
    and the same bound holds with eps = max{1 - vhat(ihat)/v(i*), vhat(ihat)/v(ihat) - 1}.
    Section 6.1 writes ">=" here, so this plug-in uses ">=".
"""
import numpy as np

from ..core import Algorithm


class FujiiYoshida(Algorithm):
    can_switch = True
    consistent = True

    def __init__(self, theta=0.646, tau=0.313, name="fujii_yoshida"):
        self.theta, self.tau, self.name = theta, tau, name

    def params(self):
        return {"theta": self.theta, "tau": self.tau}

    def breakpoints(self):
        return [self.tau]

    def reset(self, vhat, dists=None):
        self.vhat = np.asarray(vhat, dtype=float)
        self.ihat = int(np.argmax(self.vhat))
        self.secretary = False
        self.t_M = None
        self.trigger = None
        self.seen = -np.inf

    def triggers(self, i, v):
        return abs(1.0 - self.vhat[i] / v) > self.theta

    def step(self, i, t, v):
        if self.triggers(i, v) and not self.secretary:
            self.secretary, self.t_M, self.trigger = True, t, i
        if not self.secretary and i == self.ihat:
            p = 1.0
        elif self.secretary and t > self.tau and v > self.seen:
            p = 1.0
        else:
            p = 0.0
        self.seen = max(self.seen, v)
        return p

    def switch_info(self):
        return (self.secretary, self.t_M, self.trigger)


class FujiiYoshidaRefined(FujiiYoshida):
    def __init__(self, theta=0.646, tau=0.313, name="fujii_yoshida_refined"):
        super().__init__(theta, tau, name)

    def triggers(self, i, v):
        vh = self.vhat[self.ihat]
        return (1.0 - vh / v >= self.theta) or (i == self.ihat and vh / v - 1.0 >= self.theta)
