"""Part A: the two new papers (Chen and Tang arXiv 2612.14669; Balkanski et al. arXiv 2612.13514).

One command, from the repo root:   .venv/bin/python experiments/new_papers/run.py
(about 15 to 25 minutes on 12 processes). Writes results/new_papers/:

  thresholds.csv     Chen-Tang sentinel thresholds (Appendix B.1) next to TopTwo's tau_H (Table 1)
  sentinel.csv       p_m(tau) = P(success with m candidates above every prediction), both threshold
                     sets, m = 1..300 (Chen-Tang eq. (8) = Balkanski et al. Lemma 46), plus
                     exact_dp cross-checks on spike instances for m <= 5
  canonical.csv      exact P(best) and ratio of every rule on three hand-built instances
  worst_case.csv     adversary-found worst P(best) and worst ratio, n = 3, 4, 5 (exact objective)
  eps_curve.csv      adversary-found worst ratio inside narrow error bands, n = 4
  mc_eps.csv         Monte Carlo AVERAGE ratio and P(best) on random_error instances, n = 20
  fig_eps_curve.png, fig_mc_eps.png, fig_sentinel.png
  lp_upper_bound.json (experiments/new_papers/lp_upper_bound.py, run from here)
  meta.json          seeds, budgets, runtimes, versions

Labels: everything from the adversary is "adversary-found" (it can refute a claim, never prove
one); Monte Carlo numbers are averages with 95% CIs; p_m and the LP are numerical evaluations of
the papers' own formulas.
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from secretary import generators as G  # noqa: E402
from secretary.adversary import exact_dp, search  # noqa: E402
from secretary.algorithms import (BlindTrust, ChenTangDeterministic, ChenTangDeterministicSmooth,  # noqa: E402
                                  ChenTangSingle, ChenTangSingleSmooth, ChenTangTwo,
                                  ChenTangTwoSmooth, Dynkin, FujiiYoshida, FujiiYoshidaRefined,
                                  Karisani, OrdinalClassRule, TopTwo)
from secretary.algorithms.chen_tang import (S_STAR, SENTINEL_TAIL, SENTINEL_TAUS, W_STAR,  # noqa: E402
                                            sentinel_success)
from secretary.algorithms.toptwo import TAU_H, TAU_H_TAIL  # noqa: E402
from secretary.core import Instance, run  # noqa: E402

OUT = ROOT / "results" / "new_papers"
SEED = 2612
WORKERS = min(12, os.cpu_count() or 1)

ALGS = {
    "toptwo": TopTwo,
    "ct_two": ChenTangTwo,
    "ct_two_smooth": ChenTangTwoSmooth,
    "ct_single": ChenTangSingle,
    "ct_single_smooth": ChenTangSingleSmooth,
    "ct_det": ChenTangDeterministic,
    "ct_det_smooth": ChenTangDeterministicSmooth,
    "fy": FujiiYoshida,
    "fy_refined": FujiiYoshidaRefined,
    "alg1_rosp": Karisani.rosp,
    "dynkin": Dynkin,
    "ordinal_class": lambda: OrdinalClassRule(k=5, delta=0.05, floor=0.30),
    "blind_trust": BlindTrust,
}
#: claimed worst-case guarantees as the sources state them
CLAIM_PBEST = {"toptwo": 0.306, "ct_two": S_STAR, "ct_single": W_STAR, "ct_det": 0.25,
               "dynkin": 1 / math.e}
CLAIM_RATIO = {"toptwo": 0.306, "ct_two": S_STAR, "ct_two_smooth": S_STAR, "ct_single": W_STAR,
               "ct_single_smooth": W_STAR, "ct_det": 0.25, "ct_det_smooth": 0.25, "fy": 0.215,
               "fy_refined": 0.215, "alg1_rosp": 0.221, "dynkin": 1 / math.e}
#: which error measure the consistency term of each claim uses
CLAIM_EPS = {"ct_two_smooth": "eps2", "ct_single_smooth": "eps1", "ct_det_smooth": "eps1",
             "fy": "eps", "fy_refined": "eps1", "alg1_rosp": "eps", "blind_trust": "eps"}
EPS_FN = {"eps": lambda inst: inst.eps, "eps1": lambda inst: inst.eps_k(1),
          "eps2": lambda inst: inst.eps_k(2)}
EPS_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0, 1.5]
SNAP = 0.1
WC_BUDGET = dict(n_random=150, n_polish=4, maxiter=300)
CURVE_BUDGET = dict(n_random=80, n_polish=3, maxiter=200)


def claimed_curve(name, e):
    c = CLAIM_RATIO.get(name, 0.0)
    if name in CLAIM_EPS:
        c = max(c, (1 - e) / (1 + e))
    return c


# ------------------------------------------------------------------------------ tasks
def wc_task(args):
    name, n, objective, snap = args
    alg = ALGS[name]()
    t0 = time.perf_counter()
    r = search(alg, n, objective=objective, snap=snap, seed=SEED + 97 * n, exact_fn="dp", **WC_BUDGET)
    inst = Instance(r.v, r.vhat)
    return {"algorithm": name, "n": n, "objective": objective, "snap": snap,
            "worst_found": r.recheck["ratio"], "method": r.recheck["method"],
            "eps": inst.eps, "eps1": inst.eps_k(1), "eps2": inst.eps_k(2),
            "v": json.dumps(np.round(r.v, 6).tolist()), "vhat": json.dumps(np.round(r.vhat, 6).tolist()),
            "evaluations": r.evaluations, "seed": SEED + 97 * n, "runtime_s": time.perf_counter() - t0}


def curve_task(args):
    name, measure, e = args
    alg = ALGS[name]()
    lo, hi = max(0.0, e - 0.01), e + 0.01
    t0 = time.perf_counter()
    r = search(alg, 4, objective="ratio", snap=SNAP, eps_lo=lo, eps_hi=hi, eps_fn=EPS_FN[measure],
               seed=SEED + int(1000 * e), exact_fn="dp", **CURVE_BUDGET)
    inst = Instance(r.v, r.vhat)
    got = EPS_FN[measure](inst)
    return {"algorithm": name, "measure": measure, "eps_target": e, "eps_found": got,
            "in_band": int(lo - 1e-9 <= got <= hi + 1e-9), "worst_ratio_found": r.recheck["ratio"],
            "claimed": claimed_curve(name, got) if (measure == CLAIM_EPS.get(name, "eps")) else "",
            "seed": SEED + int(1000 * e), "runtime_s": time.perf_counter() - t0}


def mc_task(args):
    name, e = args
    alg = ALGS[name]()
    rng = np.random.default_rng(SEED + int(100 * e))
    ratios, best = [], []
    for _ in range(20):
        inst = G.random_error(20, e, rng)
        for _ in range(500):
            res = run(alg, inst, rng.random(inst.n))
            ratios.append(res.expected_value / inst.v_star)
            best.append(res.hire_probs[inst.i_star])
    r, b = np.array(ratios), np.array(best)
    se_r, se_b = r.std(ddof=1) / math.sqrt(len(r)), b.std(ddof=1) / math.sqrt(len(b))
    return {"algorithm": name, "eps": e, "ratio_mean": r.mean(), "ratio_lo": r.mean() - 1.96 * se_r,
            "ratio_hi": r.mean() + 1.96 * se_r, "pbest_mean": b.mean(), "pbest_lo": b.mean() - 1.96 * se_b,
            "pbest_hi": b.mean() + 1.96 * se_b, "n_samples": len(r), "instances": 20, "n": 20,
            "generator": "random_error", "seed": SEED + int(100 * e)}


# ------------------------------------------------------------------------------ helpers
def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def spike_instance(m, extra=1):
    """Candidate 0 top-predicted and exact; `extra` accurate low candidates; m candidates whose
    values exceed every prediction (their predictions are low and distinct). This is the
    sentinel structure of Chen-Tang Section 3.3 / Balkanski et al. Appendix C.3."""
    n = 1 + extra + m
    vhat = np.array([1.0] + [0.5 / (k + 1) for k in range(extra)] + [0.01 / (k + 1) for k in range(m)])
    v = vhat.copy()
    v[1 + extra:] = 10.0 ** (3 + np.arange(m))          # widely spaced spikes
    return Instance(v, vhat, name=f"spikes(m={m},extra={extra})")


def thresholds_and_sentinel():
    rows = []
    for j in range(1, 26):
        ct = SENTINEL_TAUS[j - 1] if j <= len(SENTINEL_TAUS) else SENTINEL_TAIL
        tt = TAU_H[j - 1] if j <= len(TAU_H) else TAU_H_TAIL
        rows.append({"j": j, "tau_chen_tang_B1": ct, "tau_H_toptwo": tt, "difference": tt - ct})
    write_csv(OUT / "thresholds.csv", rows)
    srows = []
    for m in range(1, 301):
        srows.append({"m": m, "p_m_chen_tang": sentinel_success(m),
                      "p_m_toptwo": sentinel_success(m, TAU_H, TAU_H_TAIL)})
    # exact cross-check on the plug-ins themselves (spike instances, m <= 5)
    for r in srows[:5]:
        inst = spike_instance(r["m"])
        r["exact_ct_two_on_spikes"] = exact_dp(ChenTangTwo(), inst)[1]
        r["exact_toptwo_on_spikes"] = exact_dp(TopTwo(), inst)[1]
    write_csv(OUT / "sentinel.csv", srows)
    # Balkanski et al. Lemma 45 bound at |M| = 140
    from scipy import stats
    lb = 0.25 * math.log(4) - 1 / 141 - stats.binom.cdf(13, 140, 3 / 20)
    return srows, lb


def canonical():
    """Three hand-built instances, exact for every rule."""
    insts = [
        spike_instance(1, extra=2),
        Instance([1.0, 0.5, 0.25, 0.9], [1.0, 0.5, 0.25, 0.125], name="one_low_spike_below_vhat1"),
        Instance([0.6, 1.0, 0.3, 0.2], [1.0, 0.6, 0.3, 0.2], name="top_two_swapped"),
    ]
    rows = []
    for inst in insts:
        for name, f in ALGS.items():
            r, pb = exact_dp(f(), inst)
            rows.append({"instance": inst.name, "algorithm": name, "ratio": r, "pbest": pb,
                         "eps": inst.eps, "eps1": inst.eps_k(1), "eps2": inst.eps_k(2),
                         "v": json.dumps(inst.v.tolist()), "vhat": json.dumps(inst.vhat.tolist())})
    write_csv(OUT / "canonical.csv", rows)
    return rows


def figures(curve, mc, srows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["toptwo", "ct_two", "ct_two_smooth", "ct_single_smooth", "ct_det_smooth", "fy",
            "alg1_rosp", "dynkin", "ordinal_class"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k, name in enumerate(show):
        pts = sorted((r["eps_found"], r["worst_ratio_found"]) for r in curve
                     if r["algorithm"] == name and r["measure"] == "eps" and r["in_band"])
        if pts:
            ax.plot(*zip(*pts), marker="o", ms=3, lw=1.2, label=name, color=f"C{k}")
    e = np.linspace(0, 1.5, 200)
    ax.plot(e, (1 - e) / (1 + e), "k:", lw=1, label="(1-eps)/(1+eps)")
    ax.axhline(S_STAR, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("eps = max_i |1 - vhat_i/v_i| (band of width 0.02)")
    ax.set_ylabel("worst ratio found (adversary, n = 4, exact)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Adversary-found worst-case ratio vs eps (an upper estimate of the true worst case)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_eps_curve.png", dpi=140)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, name in enumerate(show):
        pts = sorted((r["eps"], r["ratio_mean"], r["ratio_lo"], r["ratio_hi"], r["pbest_mean"])
                     for r in mc if r["algorithm"] == name)
        if pts:
            x, m_, lo, hi, pb = zip(*pts)
            axs[0].errorbar(x, m_, yerr=[np.subtract(m_, lo), np.subtract(hi, m_)], marker="o", ms=3,
                            lw=1, capsize=2, label=name, color=f"C{k}")
            axs[1].plot(x, pb, marker="o", ms=3, lw=1, label=name, color=f"C{k}")
    axs[0].set_title("Monte Carlo AVERAGE ratio, random_error, n = 20 (95% CI)")
    axs[1].set_title("Monte Carlo AVERAGE P(hire the best), same runs")
    for a in axs:
        a.set_xlabel("eps")
        a.set_ylim(0, 1.02)
    axs[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mc_eps.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    m = [r["m"] for r in srows]
    ax.plot(m, [r["p_m_chen_tang"] for r in srows], label="Chen-Tang thresholds (App. B.1)")
    ax.plot(m, [r["p_m_toptwo"] for r in srows], label="TopTwo tau_H (Table 1)", ls="--")
    ax.axhline(S_STAR, color="grey", lw=0.8, ls=":", label="S* = 0.30607644")
    ax.set_xscale("log")
    ax.set_xlabel("m = number of candidates above every prediction")
    ax.set_ylabel("p_m (sentinel success)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sentinel.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    meta = {"seed": SEED, "workers": WORKERS, "snap": SNAP, "wc_budget": WC_BUDGET,
            "curve_budget": CURVE_BUDGET, "eps_grid": EPS_GRID, "python": platform.python_version(),
            "numpy": np.__version__, "algorithms": {k: ALGS[k]().params() for k in ALGS},
            "ordinal_class_note": "k=5, delta=0.05, floor=0.30: a representative Task 4 rule"}
    srows, lb45 = thresholds_and_sentinel()
    meta["lemma45_bound_at_140"] = lb45
    meta["sentinel_min"] = {
        "chen_tang": min((r["p_m_chen_tang"], r["m"]) for r in srows),
        "toptwo": min((r["p_m_toptwo"], r["m"]) for r in srows)}
    print("sentinel min:", meta["sentinel_min"], "Lemma 45 bound at 140:", lb45, flush=True)
    canonical()
    print("canonical done", flush=True)

    wc_jobs = [(a, n, "pbest", SNAP) for a in ALGS for n in (3, 4, 5)]
    wc_jobs += [(a, n, "pbest", 0.0) for a in ALGS for n in (3, 4)]
    wc_jobs += [(a, n, "ratio", SNAP) for a in ALGS for n in (3, 4, 5)]
    curve_jobs = [(a, "eps", e) for a in ALGS for e in EPS_GRID]
    curve_jobs += [(a, m, e) for a, m in CLAIM_EPS.items() if m != "eps" for e in EPS_GRID]
    mc_jobs = [(a, e) for a in ALGS for e in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0)]
    with ProcessPoolExecutor(WORKERS) as ex:
        f_wc = [ex.submit(wc_task, j) for j in wc_jobs]
        f_cv = [ex.submit(curve_task, j) for j in curve_jobs]
        f_mc = [ex.submit(mc_task, j) for j in mc_jobs]
        wc = [f.result() for f in f_wc]
        print("worst case done", flush=True)
        curve = [f.result() for f in f_cv]
        print("curve done", flush=True)
        mc = [f.result() for f in f_mc]
    for r in wc:
        r["claimed"] = (CLAIM_PBEST.get(r["algorithm"], "") if r["objective"] == "pbest"
                        else CLAIM_RATIO.get(r["algorithm"], ""))
    write_csv(OUT / "worst_case.csv", wc)
    write_csv(OUT / "eps_curve.csv", curve)
    write_csv(OUT / "mc_eps.csv", mc)
    figures(curve, mc, srows)

    import lp_upper_bound
    meta["lp"] = lp_upper_bound.main()
    meta["runtime_s"] = time.perf_counter() - t0
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"done in {meta['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
