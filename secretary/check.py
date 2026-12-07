"""Run every applicable gate on one plug-in. Usage (from the repo root):

    .venv/bin/python -m secretary.check karisani_rosp
    .venv/bin/python -m secretary.check "secretary.algorithms:Dynkin" --kwargs '{"tau": 0.33}'
    .venv/bin/python -m secretary.check "secretary.algorithms:Karisani.rosp"

Spec: a preset name from PRESETS, or "module:Factory" where Factory is a class or a
classmethod path (Class.method); --kwargs passes JSON keyword arguments to it.

Gates (each prints PASS, FAIL or SKIP with the reason):
  G1  cutoff rules only (plug-ins with a tau that ignore predictions, i.e. Dynkin): the exact
      evaluator matches the closed-form hire probabilities by rank, n = 1..7.
  G2  Monte Carlo agrees with the exact evaluator within 4 standard errors, random instances,
      n = 3..6 (only for plug-ins that declare their breakpoints, which every plug-in must).
  G3  no generated instance scores below the claimed bound (secretary/bounds.py, or the
      plug-in's own claimed_bound(inst) method): exact for n <= 7, Monte Carlo with a 10x
      fresh-seed recheck for n = 20. SKIP if no bound is claimed.
  G4  consistency: if the plug-in sets consistent = True, ratio exactly 1 at eps = 0.
  WC  worst-case search (secretary.adversary) for n = 3..5, reported against the claimed bound.
  ST  distribution-based plug-ins (stochastic_guarantee set): E[ALG]/E[max] >= the guarantee
      within the 95% CI on several synthetic distribution families.
Exit code 1 if any gate fails.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys

import numpy as np

from . import generators as G
from .algorithms import Dynkin, Karisani
from .core import Instance
from .evaluate import cutoff_expected, exact, monte_carlo, stochastic

PRESETS = {
    "dynkin": lambda: Dynkin(),
    "karisani_rosp": Karisani.rosp,
    "karisani_cosp": Karisani.cosp,
}
NEEDS_ERR_BELOW_1 = {"hard_underpredicted_best", "fy_adversarial"}
ERRS = [0.0, 0.1, 0.3, 0.5, 0.6, 0.65, 0.7, 0.9, 0.99, 1.5, 3.0]


def load(spec: str, kwargs: dict | None = None):
    kwargs = kwargs or {}
    if spec in PRESETS and not kwargs:
        return PRESETS[spec]()
    mod, _, path = spec.partition(":")
    obj = importlib.import_module(mod)
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj(**kwargs)


def _bound_fn(alg):
    if hasattr(alg, "claimed_bound"):
        return alg.claimed_bound
    from .bounds import claimed_bound
    try:
        claimed_bound(alg, Instance([1.0, 2.0], [1.0, 2.0]))
    except KeyError:
        return None
    return lambda inst: claimed_bound(alg, inst)


def _instances(n, seed, reps=2):
    rng = np.random.default_rng(seed)
    for name, f in G.DETERMINISTIC.items():
        for e in ERRS:
            if e >= 1 and name in NEEDS_ERR_BELOW_1:
                continue
            for _ in range(reps):
                yield f(n, e, rng)


def g1(alg):
    if not (isinstance(alg, Dynkin) or getattr(alg, "cutoff_rule", False)):
        return "SKIP", "not a cutoff rule"
    worst = 0.0
    for n in range(1, 8):
        v = np.random.default_rng(n).permutation(np.arange(1, n + 1) * 1.3 + 0.01 * np.arange(n))
        e = exact(alg, Instance(v, v + 1e-3 * np.arange(n)))
        worst = max(worst, abs(e.mean - cutoff_expected(v, alg.tau)["ratio"]))
    return ("PASS" if worst < 1e-9 else "FAIL"), f"max |exact - formula| = {worst:.2e}"


def g2(alg):
    if getattr(alg, "stochastic_guarantee", None) is not None:
        return "SKIP", "distribution-based plug-in (see ST)"
    worst = 0.0
    for n in (3, 4, 5, 6):
        rng = np.random.default_rng(100 + n)
        for name, f in G.DETERMINISTIC.items():
            e = 0.4 if name in NEEDS_ERR_BELOW_1 else 0.8
            inst = f(n, e, rng)
            ex = exact(alg, inst)
            mc = monte_carlo(alg, inst, 4000, seed=n)
            z = abs(mc.mean - ex.mean) / max(mc.se, 1e-12)
            if mc.se == 0:
                z = 0.0 if abs(mc.mean - ex.mean) < 1e-9 else math.inf
            worst = max(worst, z)
    return ("PASS" if worst <= 4 else "FAIL"), f"max |MC - exact| / se = {worst:.2f}"


def g3(alg):
    bound = _bound_fn(alg)
    if bound is None:
        return "SKIP", "no claimed bound for this plug-in"
    lo_margin, fails = math.inf, []
    for n in (2, 3, 5, 7):
        for inst in _instances(n, 7 * n):
            r = exact(alg, inst).mean - bound(inst)
            lo_margin = min(lo_margin, r)
            if r < -1e-12:
                fails.append((inst.name, r))
    for inst in _instances(20, 99, reps=1):
        e = monte_carlo(alg, inst, 2000, 1)
        if e.hi < bound(inst):
            e2 = monte_carlo(alg, inst, 20000, 12345)
            if e2.hi < bound(inst):
                fails.append((inst.name, e2.mean - bound(inst)))
    return ("FAIL" if fails else "PASS"), f"min exact margin {lo_margin:.4f}; failures {fails[:3]}"


def g4(alg):
    if not getattr(alg, "consistent", False):
        return "SKIP", "plug-in does not claim consistency"
    bad = []
    for n in (2, 3, 5, 7):
        inst = G.random_error(n, 0.0, np.random.default_rng(n))
        m = exact(alg, inst).mean
        if m != 1.0:
            bad.append((n, m))
    return ("FAIL" if bad else "PASS"), f"eps = 0 ratios != 1: {bad}"


def wc(alg):
    bound = _bound_fn(alg)
    if bound is None or getattr(alg, "stochastic_guarantee", None) is not None:
        return "SKIP", "no worst-case bound claimed"
    from .adversary import search
    res = []
    for n in (3, 4, 5):
        r = search(alg, n, theta=getattr(alg, "theta", None), n_random=200, n_structured=40,
                   n_polish=4, maxiter=300, seed=n)
        inst = Instance(r.v, r.vhat)
        res.append((n, round(r.recheck["ratio"], 4), round(bound(inst), 4)))
    bad = [x for x in res if x[1] < x[2] - 1e-9]
    return ("FAIL" if bad else "PASS"), f"(n, worst found, bound there): {res}"


def st(alg):
    g = getattr(alg, "stochastic_guarantee", None)
    if g is None:
        return "SKIP", "not distribution-based"
    out, bad = [], []
    for fam_fn in getattr(alg, "check_families", None) or _default_families():
        fam = fam_fn()
        r = stochastic(alg, fam, 4000, 3)
        out.append((fam.name, round(r.ratio_to_emax, 4), round(r.hi, 4)))
        if r.hi < g:
            bad.append(fam.name)
    return ("FAIL" if bad else "PASS"), f"guarantee {g}; (family, E[ALG]/E[max], CI hi): {out}"


def _default_families():
    return [lambda s=s, n=n: G.stochastic_from_dists(n, s, np.random.default_rng(int(10 * s) + n))
            for n in (2, 10) for s in (0.3, 1.0)]


GATES = [("G1", g1), ("G2", g2), ("G3", g3), ("G4", g4), ("WC", wc), ("ST", st)]


def run_all(alg, gates=None, verbose=True):
    results = {}
    for name, fn in GATES:
        if gates and name not in gates:
            continue
        status, msg = fn(alg)
        results[name] = (status, msg)
        if verbose:
            print(f"{name}: {status}  {msg}", flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--kwargs", default="{}")
    ap.add_argument("--gates", default="", help="comma-separated subset, e.g. G2,G3")
    a = ap.parse_args(argv)
    alg = load(a.spec, json.loads(a.kwargs))
    print(f"plug-in: {alg.name}  params: {alg.params()}")
    res = run_all(alg, [g for g in a.gates.split(",") if g] or None)
    return 1 if any(s == "FAIL" for s, _ in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
