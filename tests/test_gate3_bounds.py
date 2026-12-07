"""Gate 3: no algorithm scores below its claimed bound (secretary/bounds.py) on generated
instances.

- n <= 7: exact evaluator. A ratio below the bound (beyond 1e-12 floating-point rounding) fails.
- n > 7: Monte Carlo. If the 95% CI upper end is below the bound, re-check that instance with
  10x samples and a fresh seed; only a failure that survives the re-check fails the test.
- threshold_window instances (eps just above each algorithm's theta) are included like any
  other family; their minimum ratio is also written to results/sim/threshold_window_min.csv
  without interpretation (the verifier phase judges it).
"""
import csv
import os

import numpy as np
import pytest

from secretary import generators as g
from secretary.algorithms import learning_augmented
from secretary.bounds import claimed_bound
from secretary.evaluate import exact, monte_carlo

NUM_TOL = 1e-12
ALGS = learning_augmented()
ERRS = [0.0, 0.1, 0.3, 0.5, 0.58, 0.6, 0.65, 0.7, 0.8, 0.9, 0.99, 1.5, 3.0]
NEEDS_ERR_BELOW_1 = {"hard_underpredicted_best", "fy_adversarial"}
OFFSETS = [1e-4, 1e-3, 3e-3, 5e-3]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _instances(n, seed, reps):
    rng = np.random.default_rng(seed)
    for name, f in g.DETERMINISTIC.items():
        for e in ERRS:
            if e >= 1 and name in NEEDS_ERR_BELOW_1:
                continue
            for _ in range(reps):
                yield f(n, e, rng)


def _window_instances(alg, n, seed):
    rng = np.random.default_rng(seed)
    for off in OFFSETS:
        for kind in ("hard", "random"):
            for _ in range(2):
                yield g.threshold_window(n, off, rng, alg.theta, kind)


@pytest.mark.parametrize("alg", ALGS, ids=lambda a: a.name)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_exact_small_n(alg, n):
    reps = 1 if n == 7 else 3
    insts = list(_instances(n, 10 + n, reps))
    if alg.theta is not None:
        insts += list(_window_instances(alg, n, 20 + n))
    for inst in insts:
        r = exact(alg, inst).mean
        b = claimed_bound(alg, inst)
        assert r >= b - NUM_TOL, (alg.name, inst.name, n, inst.eps, r, b)


@pytest.mark.parametrize("alg", ALGS, ids=lambda a: a.name)
@pytest.mark.parametrize("n", [15, 40])
def test_monte_carlo_larger_n(alg, n):
    insts = list(_instances(n, 30 + n, 1))
    if alg.theta is not None:
        insts += list(_window_instances(alg, n, 40 + n))
    for k, inst in enumerate(insts):
        b = claimed_bound(alg, inst)
        est = monte_carlo(alg, inst, 1500, seed=1000 + k)
        if est.hi + NUM_TOL >= b:
            continue
        recheck = monte_carlo(alg, inst, 15000, seed=900000 + k)   # fresh seed, 10x samples
        assert recheck.hi + NUM_TOL >= b, (alg.name, inst.name, n, inst.eps, est, recheck, b)


def test_record_threshold_window_minimum():
    """Record, per algorithm, the minimum exact ratio found in the threshold window (n <= 6)
    next to the claimed bound there. Pure bookkeeping; the bound check itself is above."""
    rows = []
    for alg in ALGS:
        if alg.theta is None:
            continue
        best = None
        for n in (2, 3, 4, 5, 6):
            for inst in _window_instances(alg, n, 50 + n):
                r = exact(alg, inst).mean
                b = claimed_bound(alg, inst)
                if best is None or r < best["min_ratio"]:
                    best = {"algorithm": alg.name, "theta": alg.theta, "n": n, "eps": inst.eps,
                            "instance": inst.name, "min_ratio": r, "claimed_bound_at_eps": b,
                            "consistency_term": (1 - inst.eps) / (1 + inst.eps),
                            "method": "exact", "seed": 50 + n}
        rows.append(best)
    path = os.path.join(ROOT, "results", "sim", "threshold_window_min.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert len(rows) == 4
