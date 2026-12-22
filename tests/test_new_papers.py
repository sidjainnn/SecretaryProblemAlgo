"""Part A: TopTwo (Balkanski et al., arXiv 2612.13514) and the Chen and Tang plug-ins
(arXiv 2612.14669), the eps_k error measure, the memoized exact evaluator, the P(best) adversary
objective and the LP upper-bound tools."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from secretary import generators as G
from secretary.adversary import exact_dp, search
from secretary.algorithms import (BlindTrust, ChenTangDeterministic, ChenTangDeterministicSmooth,
                                  ChenTangSingle, ChenTangSingleSmooth, ChenTangTwo, ChenTangTwoSmooth,
                                  Dynkin, FujiiYoshida, FujiiYoshidaRefined, Karisani, TopTwo, new_papers)
from secretary.algorithms.chen_tang import (C_CUT, S_STAR, SENTINEL_TAUS, W_STAR, det_cutoffs,
                                            sentinel_success)
from secretary.algorithms.toptwo import TAU_H, TAU_H_TAIL
from secretary.check import run_all
from secretary.core import Instance, run
from secretary.evaluate import exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "new_papers"))


def spikes(m, extra=1):
    n = 1 + extra + m
    vhat = np.array([1.0] + [0.5 / (k + 1) for k in range(extra)] + [0.01 / (k + 1) for k in range(m)])
    v = vhat.copy()
    v[1 + extra:] = 10.0 ** (3 + np.arange(m))
    return Instance(v, vhat)


# ------------------------------------------------------------------------------- eps_k
def test_eps_k_special_cases():
    rng = np.random.default_rng(0)
    for n in (2, 3, 5, 8):
        for e in (0.0, 0.2, 0.7, 2.0):
            inst = G.random_error(n, e, rng)
            assert inst.eps_k(n) == pytest.approx(inst.eps)          # eq. (4)
            assert inst.eps_k(50) == pytest.approx(inst.eps)
            assert inst.eps_k(1) == pytest.approx(max(inst.eps_refined, 0.0))   # eq. (3) = FY 6.1
            errs = [inst.eps_k(k) for k in range(1, n + 1)]
            assert all(a <= b + 1e-12 for a, b in zip(errs, errs[1:]))      # Proposition 2.6
            assert inst.v[inst.top_predicted(1)[0]] / inst.v_star >= (1 - inst.eps_k(n)) / (1 + inst.eps_k(n)) - 1e-12


def test_eps_k_zero_iff_topk_correct():
    # Definition 2.1: top-2 values exact, everyone else at most vhat_2 (their own predictions wrong)
    inst = Instance([5.0, 3.0, 1.0, 2.9], [5.0, 3.0, 2.0, 0.5])
    assert inst.eps_k(2) == 0.0 and inst.eps_k(1) == 0.0 and inst.eps > 0
    assert Instance([5.0, 3.0, 3.5], [5.0, 3.0, 0.5]).eps_k(2) == pytest.approx(1 - 3.0 / 3.5)


# ------------------------------------------------------------------------------- exact_dp
def test_exact_dp_matches_enumeration():
    algs = [Dynkin(), FujiiYoshida(), FujiiYoshidaRefined(), Karisani.rosp(), Karisani.cosp(),
            BlindTrust()] + new_papers()
    rng = np.random.default_rng(1)
    worst = 0.0
    for n in (2, 3, 4):
        for name, f in G.DETERMINISTIC.items():
            inst = f(n, 0.45, rng)
            for a in algs:
                e = exact(a, inst)
                r, pb = exact_dp(a, inst)
                worst = max(worst, abs(e.mean - r), abs(e.p_best - pb))
    assert worst < 1e-12


# ------------------------------------------------------------------------------- consistency
@pytest.mark.parametrize("alg", new_papers(), ids=lambda a: a.name)
def test_consistency_exact_one(alg):
    for n in (1, 2, 3, 5, 7):
        inst = G.random_error(n, 0.0, np.random.default_rng(n))
        r, pb = exact_dp(alg, inst)
        assert r == 1.0 and pb == 1.0


def test_topk_correct_predictions_select_candidate_1():
    """Definition 2.1 consistency with only the top-k predictions right (others wrong but low)."""
    inst2 = Instance([5.0, 3.0, 1.0, 2.9, 0.3], [5.0, 3.0, 2.0, 0.5, 0.4])     # eps_2 = 0
    for a in (ChenTangTwo(), ChenTangTwoSmooth()):
        assert exact_dp(a, inst2) == (1.0, 1.0)
    inst1 = Instance([5.0, 3.5, 1.0, 4.9], [5.0, 3.0, 2.0, 0.5])               # eps_1 = 0
    for a in (ChenTangSingle(), ChenTangSingleSmooth(), ChenTangDeterministic(),
              ChenTangDeterministicSmooth()):
        assert exact_dp(a, inst1) == (1.0, 1.0)


# ------------------------------------------------------------------------------- sentinel
def test_sentinel_success_matches_closed_form_and_plugins():
    assert sentinel_success(1) == pytest.approx((1 - SENTINEL_TAUS[0]) ** 2 / 2, abs=1e-12)
    assert sentinel_success(1) > S_STAR                                   # Proposition B.1
    for m in (1, 2, 3, 4):
        inst = spikes(m)
        assert exact_dp(ChenTangTwo(), inst)[1] == pytest.approx(sentinel_success(m), abs=2e-9)
        assert exact_dp(TopTwo(), inst)[1] == pytest.approx(sentinel_success(m, TAU_H, TAU_H_TAIL), abs=2e-9)


def test_sentinel_minimum_over_m():
    # m <= 60 here (fast); experiments/new_papers/run.py covers m <= 300
    ct = [sentinel_success(m, grid=20001) for m in range(1, 61)]
    tt = [sentinel_success(m, TAU_H, TAU_H_TAIL, grid=20001) for m in range(1, 61)]
    assert min(ct) >= S_STAR - 1e-9 and int(np.argmin(ct)) + 1 in (1, 4, 5)
    assert min(tt) > 0.306                                                # Lemma 44, m <= 60
    from scipy import stats
    lb = 0.25 * math.log(4) - 1 / 141 - stats.binom.cdf(13, 140, 3 / 20)  # Lemma 45 at |M| = 140
    assert lb > 0.306


# ------------------------------------------------------------------------------- paper facts
def test_deterministic_cutoffs_table():
    # Section 6.2 table: n = 4..8 -> s = 1, 1, 1, 1, 2; and s = 0 for n = 2, 3
    assert [det_cutoffs(n)[1] for n in range(4, 9)] == [1, 1, 1, 1, 2]
    assert det_cutoffs(2)[1] == 0 and det_cutoffs(3)[1] == 0
    assert all(det_cutoffs(n)[0] == n // 2 for n in range(2, 20))


def test_deterministic_tight_quarter():
    # one large candidate, candidate 1 exact, n = 4: success needs large after position s = 1 and
    # before candidate 1: (n-s)(n-s-1)/(2n(n-1)) = 1/4 exactly (Section 6.1)
    inst = Instance([1.0, 0.4, 0.2, 30.0], [1.0, 0.4, 0.2, 0.1])
    assert exact_dp(ChenTangDeterministic(), inst)[1] == pytest.approx(0.25, abs=1e-15)


def test_toptwo_lemma_cases():
    # Lemma 38: M empty, i2 is the best -> >= 11/32; Lemma 40: best is neither -> >= 59/192
    l38 = Instance([0.3, 0.9, 0.1], [1.0, 0.5, 0.2])
    l40 = Instance([0.2, 0.6, 0.9], [1.0, 0.5, 0.1])
    assert exact_dp(TopTwo(), l38)[1] >= 11 / 32 - 1e-12
    assert exact_dp(TopTwo(), l40)[1] >= 59 / 192 - 1e-12
    assert exact_dp(TopTwo(), l40)[1] == pytest.approx(59 / 192, abs=1e-12)   # tight at n = 3


def test_algorithm2_early_acceptance_needs_candidate1_first():
    """Section 4.1: candidate 2 accepted before c only when T1 < T2 (implied, not tested in the
    pseudocode)."""
    rng = np.random.default_rng(3)
    alg = ChenTangTwo()
    seen_early = 0
    for _ in range(4000):
        n = int(rng.integers(3, 7))
        v = rng.exponential(1, n) + 0.01
        vhat = v * np.where(rng.random(n) < 0.5, 1.0, rng.uniform(0.3, 3, n))
        try:
            inst = Instance(v, vhat)
        except ValueError:
            continue
        t = rng.random(n)
        res = run(alg, inst, t)
        c1, c2 = inst.top_predicted(2)
        # the early exception of (14): candidate 2 good (v2 = vhat2) and accepted before c.
        # (A LARGE candidate 2 can also be accepted before c, by the sentinel thresholds; that is
        # not the exception.)
        if res.hire_probs[c2] > 0 and t[c2] < C_CUT and inst.v[c2] == inst.vhat[c2]:
            seen_early += 1
            assert t[c1] < t[c2]
    assert seen_early > 0


def test_robustness_constants():
    assert W_STAR == pytest.approx((1 + math.exp(-2)) / 4)
    assert 0.3 < S_STAR < 4 / 13
    assert ChenTangTwoSmooth().theta == pytest.approx((1 - S_STAR) / (1 + S_STAR))


# ------------------------------------------------------------------------------- gates, adversary
def test_gates_fast_subset():
    r = run_all(ChenTangDeterministic(), gates=["G2", "G4", "PBR"], verbose=False)
    assert r["G2"][0] == "PASS" and r["G4"][0] == "PASS" and r["PBR"][0] == "PASS"
    r = run_all(ChenTangTwoSmooth(), gates=["G4", "PBR"], verbose=False)
    assert r["G4"][0] == "PASS" and r["PBR"][0] == "SKIP"


def test_pbest_search_rediscovers_sentinel_value():
    r = search(ChenTangTwo(), 3, objective="pbest", snap=0.1, n_random=150, n_polish=4, maxiter=300, seed=3)
    assert S_STAR - 1e-9 <= r.recheck["ratio"] <= 0.3061
    r = search(TopTwo(), 3, objective="pbest", snap=0.1, n_random=150, n_polish=4, maxiter=300, seed=3)
    assert 0.306 <= r.recheck["ratio"] <= 0.3061


def test_pbest_objective_finds_zero_for_value_rules():
    """Fujii-Yoshida guarantees value, not P(best): with all errors below theta it hires ihat even
    when ihat is not the best."""
    r = search(FujiiYoshida(), 3, objective="pbest", n_random=100, n_polish=3, maxiter=200, seed=1)
    assert r.recheck["ratio"] < 1e-6


# ------------------------------------------------------------------------------- LP tools
def test_lp_tools():
    import lp_upper_bound as L
    assert L.solve_primal(40, K=1)["value"] == pytest.approx(41 / 80, abs=1e-9)
    p = L.solve_primal(26)
    cert = L.dual_certificate(26, L.LAMBDA_PAPER)
    assert cert >= p["value"] - 1e-9                                     # weak duality
    lam = {k: v / sum(p["dual_lambda"].values()) for k, v in p["dual_lambda"].items()}
    assert L.dual_certificate(26, lam) == pytest.approx(p["value"], abs=1e-6)
    assert 0.3060764 < L.bellman_value(L.PRIOR_CT, 20001) < 0.3060766
