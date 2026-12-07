"""Claimed worst-case guarantees for each plug-in, exactly as the sources state them.
These are what gate 3 tests against; they are claims, not things this code proves."""
import math

from .core import Instance


def consistency(e: float) -> float:
    return (1.0 - e) / (1.0 + e)


SOURCES = {
    "dynkin": "P(hire best) >= tau ln(1/tau) in the continuous-time model (Dynkin 1963)",
    "blind_trust": "(1-eps)/(1+eps) (Fujii-Yoshida eq. (1); Karisani eqs. (2)-(3))",
    "fujii_yoshida": "max{0.215, (1-eps)/(1+eps)} (Fujii-Yoshida Theorem 1)",
    "fujii_yoshida_refined": "max{0.215, (1-eps')/(1+eps')}, eps' refined (Fujii-Yoshida Section 6.1)",
    "karisani_rosp": "max{0.221, (1-eps)/(1+eps)} (Karisani et al. Theorem 2)",
    "karisani_cosp": "max{0.262, (1-eps)/(1+eps)} (Karisani et al. Theorem 1)",
}


def claimed_bound(alg, inst: Instance) -> float:
    name = alg.name
    if name == "dynkin":
        return alg.tau * math.log(1.0 / alg.tau)
    if name == "blind_trust":
        return consistency(inst.eps)
    if name == "fujii_yoshida":
        return max(0.215, consistency(inst.eps))
    if name == "fujii_yoshida_refined":
        return max(0.215, consistency(inst.eps_refined))
    if name == "karisani_rosp":
        return max(0.221, consistency(inst.eps))
    if name == "karisani_cosp":
        return max(0.262, consistency(inst.eps))
    raise KeyError(f"no claimed bound recorded for {name}")
