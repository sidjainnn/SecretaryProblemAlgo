"""Research variant (not from any paper): Algorithm 1 with value-aware coins for ihat.

Identical to Karisani et al. Algorithm 1 except for the probability of hiring ihat in secretary
mode (lines 11 to 14). When ihat arrives in secretary mode, is past tau and is the best so far,
compare v_ihat with the predictions of the candidates that have NOT arrived yet (excluding ihat):
  L = max_j vhat_j / (1 + theta),   H = max_j vhat_j / (1 - theta)   (j not yet arrived)
  tier 'lo'  : v_ihat <  L   (some unseen j beats ihat unless j is in M)
  tier 'mid' : L <= v_ihat < H
  tier 'hi'  : v_ihat >= H   (ihat beats every unseen j that is not in M)
If no candidate is left, the tier is 'hi'. Hire probability is gamma[tier] when ihat triggered
the switch, delta[tier] otherwise. With gamma = (g, g, g) and delta = (d, d, d) this is exactly
Algorithm 1 (checked in tests).

The tier depends only on the arrival order and values, never on the algorithm's coins, so the
exact evaluator still applies.
"""
import numpy as np

from .karisani import Karisani

TIERS = ("lo", "mid", "hi")


class TieredKarisani(Karisani):
    def __init__(self, theta, tau, gamma, delta, beta=None, name=None):
        g = tuple(gamma) if np.ndim(gamma) else (gamma,) * 3
        d = tuple(delta) if np.ndim(delta) else (delta,) * 3
        super().__init__(theta, tau, g, d, beta, name or ("tiered_cosp" if beta is not None else "tiered_rosp"))

    def params(self):
        p = super().params()
        p["gamma"] = dict(zip(TIERS, self.gamma))
        p["delta"] = dict(zip(TIERS, self.delta))
        return p

    def reset(self, vhat, dists=None):
        super().reset(vhat, dists)
        self.unseen = np.ones(len(self.vhat), dtype=bool)

    def tier(self, v):
        mask = self.unseen.copy()
        mask[self.ihat] = False
        if not mask.any():
            return 2
        top = float(self.vhat[mask].max())
        if v < top / (1 + self.theta):
            return 0
        if v < top / (1 - self.theta):
            return 1
        return 2

    def step(self, i, t, v):
        self.unseen[i] = False
        if not self.secretary and abs(1.0 - self.vhat[i] / v) > self.theta:
            self.secretary, self.t_M, self.trigger = True, t, i
        if not self.secretary and i == self.ihat:
            p = 1.0
        elif self.secretary and t > self.tau and v > self.seen:
            if i == self.ihat:
                k = self.tier(v)
                p = self.gamma[k] if i == self.trigger else self.delta[k]
            else:
                p = 1.0
        else:
            p = 0.0
        self.seen = max(self.seen, v)
        return p
