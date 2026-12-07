"""Blind trust: hire the top-predicted candidate when it arrives."""
import numpy as np

from ..core import Algorithm


class BlindTrust(Algorithm):
    name = "blind_trust"
    consistent = True

    def reset(self, vhat, dists=None):
        self.ihat = int(np.argmax(vhat))

    def step(self, i, t, v):
        return 1.0 if i == self.ihat else 0.0
