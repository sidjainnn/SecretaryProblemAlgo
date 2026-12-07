"""A randomization over algorithms chosen before any arrival (e.g. Algorithm 1 with a random beta).

The evaluator treats it as sum_c w_c * ratio(component c); the adversary therefore fixes the
instance first and the algorithm's randomization is averaged afterwards (min over instances of
E_beta, as the random-beta analysis requires)."""
from ..core import Algorithm


class Mixture(Algorithm):
    def __init__(self, components, weights, name="mixture"):
        assert len(components) == len(weights) and abs(sum(weights) - 1) < 1e-9
        self.components = list(components)
        self.weights = [float(w) for w in weights]
        self.name = name
        self.theta = getattr(components[0], "theta", None)

    def params(self):
        return {"components": [c.params() for c in self.components], "weights": self.weights}
