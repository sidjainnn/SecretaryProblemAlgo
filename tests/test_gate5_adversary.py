"""Gate 5: the adversarial search, without being told, finds instances near the known worst cases.

Known worst cases used as targets:
  Dynkin, n = 4: worst ratio = P(hire best) with every other value -> 0 (closed form, gate 1).
  Karisani COSP: (1 - beta)(1 - gamma) = 0.2628, the Case 4 (m = 1, k_o = 0) value; the verifier's
                 minimum with the m = 1 tightening (test_gate6) is the same number.
  Karisani ROSP: 0.22224, the verifier's Case 1 (m = 2) minimum with the m = 1 tightening.
  Fujii-Yoshida: 0.215 (their Theorem 1; their constant is 0.2151 after rounding).
Starts: random instances plus structured starts spanning every case structure (case, m, k, m2)
with n <= 3, as CLAUDE.md prescribes; the starts are not told which case is the worst.
Random-only starts reach the ROSP worst case but get stuck at 0.2665 to 0.27 for COSP
(see results/verifier/AUDIT.md).
"""
import math

import pytest
from scipy import integrate

from secretary.adversary import search
from secretary.algorithms import Dynkin, FujiiYoshida, Karisani


def dynkin_pbest(n, tau):
    f = lambda t: (1 - t) ** (n - 1) + (1 - (1 - t) ** (n - 1)) * tau / t
    return integrate.quad(f, tau, 1)[0]


def test_dynkin_worst_is_pbest():
    r = search(Dynkin(), 4, seed=1, n_random=200, n_polish=4)
    assert r.recheck["ratio"] == pytest.approx(dynkin_pbest(4, 1 / math.e), abs=2e-3)


@pytest.mark.parametrize("alg,target", [
    (Karisani.cosp(), 0.36 * 0.73),
    (Karisani.rosp(), 0.222239),
    (FujiiYoshida(), 0.2150),
])
def test_adversary_finds_known_worst(alg, target):
    r = search(alg, 3, seed=8, n_random=1000, n_polish=15, theta=alg.theta)
    assert r.recheck["ratio"] == pytest.approx(target, abs=2e-3)
