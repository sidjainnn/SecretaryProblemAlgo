"""Web app for the secretary-problem-with-predictions simulator.

Run locally from the repo root:
    .venv/bin/streamlit run app/app.py

Every number on these pages comes from the `secretary` package (no duplicated logic). The app
shows the published algorithms only; research results are not part of it.
"""
from __future__ import annotations

import io
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from secretary import generators as G
from secretary.algorithms import BlindTrust, Dynkin, FujiiYoshida, FujiiYoshidaRefined, Karisani, Prophet
from secretary.core import Instance, run, sample_times
from secretary.evaluate import EXACT_MAX_N, exact, monte_carlo, stochastic
from secretary.switchlog import rows_for_instance
from secretary.viz.summary import switch_report
from secretary.viz.timeline import draw_frame, trace

# ----------------------------------------------------------------------------------- registry
ALGORITHMS = {
    "Karisani et al. Alg 1 (COSP)": Karisani.cosp,
    "Karisani et al. Alg 1 (ROSP)": Karisani.rosp,
    "Fujii-Yoshida": FujiiYoshida,
    "Fujii-Yoshida refined (Sec 6.1)": FujiiYoshidaRefined,
    "Dynkin (ignores predictions)": Dynkin,
    "Blind trust (hire ihat)": BlindTrust,
}
SWITCHING = [k for k in ALGORITHMS if ALGORITHMS[k]().can_switch]
# constant part of the bound each paper states (the full claim is max{c, (1-eps)/(1+eps)} for the
# learning-augmented ones; Dynkin's is 1/e; blind trust has only (1-eps)/(1+eps))
CLAIMED = {"karisani_cosp": 0.262, "karisani_rosp": 0.221, "fujii_yoshida": 0.215,
           "fujii_yoshida_refined": 0.215, "dynkin": 1 / math.e, "blind_trust": None}
GENERATORS = {
    "Random prediction error": "random_error",
    "Hard: true best under-predicted, another over-predicted": "hard_underpredicted_best",
    "Fujii-Yoshida adversarial": "fy_adversarial",
    "Heavy-tailed values (Pareto)": "heavy_tailed",
    "One irrelevant bad prediction": "irrelevant_bad_prediction",
}
NEEDS_ERR_BELOW_1 = {"hard_underpredicted_best", "fy_adversarial"}
MAX_WORK = 400_000            # cap on candidate-steps for live Monte Carlo on one click


def make_alg(label, overrides=None):
    a = ALGORITHMS[label]()
    if overrides and isinstance(a, Karisani):
        p = a.params()
        p.update(overrides)
        a = Karisani(p["theta"], p["tau"], p["gamma"], p["delta"], p.get("beta"), name=a.name + "_custom")
    return a


def make_instance(gen, n, err, seed):
    rng = np.random.default_rng(seed)
    return G.DETERMINISTIC[gen](n, err, rng)


def score(alg, inst, samples, seed):
    """Exact for small n, Monte Carlo otherwise. Returns (Estimate, method label)."""
    if inst.n <= 6:
        return exact(alg, inst), "exact"
    return monte_carlo(alg, inst, samples, seed), f"Monte Carlo, {samples} arrival orders"


def robust_curve(eps):
    eps = np.asarray(eps, float)
    return np.clip((1 - eps) / (1 + eps), 0, None)


def guarantee_text(alg, inst, changed):
    """The bound the source paper states for this algorithm on this instance."""
    if changed:
        return "Parameters changed from the published ones: no stated guarantee."
    name = alg.name
    if name == "dynkin":
        return "Stated guarantee: 1/e = 0.368 (ignores predictions)."
    eps = inst.eps_refined if name == "fujii_yoshida_refined" else inst.eps
    r = float(robust_curve(eps))
    if name == "blind_trust":
        return f"Stated guarantee: (1-eps)/(1+eps) = {r:.3f}."
    c = CLAIMED[name]
    e_lab = "eps_refined" if name == "fujii_yoshida_refined" else "eps"
    return (f"Stated guarantee: max{{{c}, (1-{e_lab})/(1+{e_lab})}} = {max(c, r):.3f} "
            f"({e_lab} = {eps:.3f}).")


def fmt_est(e):
    if e.method == "exact":
        return f"{e.mean:.4f} (exact)"
    return f"{e.mean:.4f}  [{e.lo:.4f}, {e.hi:.4f}]"


# ----------------------------------------------------------------------------------- page
st.set_page_config(page_title="Secretary problem with predictions: simulator", layout="wide")
st.title("Secretary problem with predictions: simulator")
st.caption("Candidates arrive at random times in [0, 1]; each must be hired or rejected on arrival. "
           "Every candidate has a predicted value. Score = E[value hired] / best value.")

tab_one, tab_many, tab_switch, tab_prophet, tab_real, tab_about = st.tabs(
    ["One instance", "Many instances", "Switch analysis", "Stochastic benchmark (prophet)",
     "Real data (precomputed)", "How it works"])

# ============================================================================ 1. one instance
with tab_one:
    left, right = st.columns([1, 2.6])
    with left:
        alg_label = st.selectbox("Algorithm", list(ALGORITHMS), key="one_alg")
        overrides = None
        base = ALGORITHMS[alg_label]()
        if isinstance(base, Karisani):
            with st.expander("Tune parameters"):
                p = base.params()
                overrides = {
                    "theta": st.slider("theta (switch if an error exceeds this)", 0.05, 2.0, float(p["theta"]), 0.01),
                    "tau": st.slider("tau (observe-only period after switching)", 0.01, 0.99, float(p["tau"]), 0.01),
                    "gamma": st.slider("gamma", 0.0, 1.0, float(p["gamma"]), 0.01),
                    "delta": st.slider("delta", 0.0, 1.0, float(p["delta"]), 0.01),
                }
                if p.get("beta") is not None:
                    overrides["beta"] = st.slider("beta (ihat's arrival time)", 0.01, 0.99, float(p["beta"]), 0.01)
                if all(abs(overrides[k] - p[k]) < 1e-12 for k in overrides):
                    overrides = None
        alg = make_alg(alg_label, overrides)

        source = st.radio("Instance", ["Generate", "Type my own"], horizontal=True, key="one_src")
        if source == "Generate":
            gen_label = st.selectbox("Family", list(GENERATORS), key="one_gen")
            gen = GENERATORS[gen_label]
            n = st.slider("Number of candidates n", 2, 30, 8)
            err_max = 0.99 if gen in NEEDS_ERR_BELOW_1 else 3.0
            err = st.slider("Prediction error eps", 0.0, err_max, min(0.7, err_max), 0.01)
            iseed = st.number_input("Instance seed", 0, 10**6, 1, key="one_iseed")
            try:
                inst = make_instance(gen, n, err, int(iseed))
            except (ValueError, AssertionError) as ex:
                st.error(f"Cannot build this instance: {ex}")
                st.stop()
        else:
            vs = st.text_input("True values (comma separated)", "10, 50, 30, 80, 20", key="one_vals")
            ps = st.text_input("Predictions (same order)", "12, 45, 90, 70, 18", key="one_pred")
            try:
                inst = Instance([float(x) for x in vs.split(",")], [float(x) for x in ps.split(",")],
                                name="custom")
            except ValueError as ex:
                st.error(f"Invalid instance: {ex}")
                st.stop()
        aseed = st.number_input("Arrival-order seed", 0, 10**6, 0, key="one_aseed")

    times = sample_times(alg, inst, np.random.default_rng(int(aseed)))
    recs = trace(alg, inst, times)
    with right:
        k = st.slider("Step through arrivals", 1, len(recs), len(recs)) - 1
        play = st.button("Play from the start")
        holder = st.empty()

        def show(kk):
            fig, (ax, axt) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [3, 1.25]})
            draw_frame(ax, axt, alg, inst, recs, kk, f"{alg.name} on {inst.name}")
            fig.tight_layout()
            holder.pyplot(fig)
            plt.close(fig)

        if play:
            for kk in range(len(recs)):
                show(kk)
                time.sleep(0.6)
        else:
            show(k)

        res = run(alg, inst, times)
        est, how = score(alg, inst, 4000, 0)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("eps (max prediction error)", f"{inst.eps:.3f}")
        c2.metric("This arrival order: E[value]/best", f"{res.expected_value / inst.v_star:.3f}")
        c3.metric("Averaged over arrival orders", f"{est.mean:.3f}", help=how)
        c4.metric("Switched to secretary mode", "yes" if res.switched else "no")
        st.caption(guarantee_text(alg, inst, overrides is not None))
        df = pd.DataFrame({"value v": inst.v, "prediction vhat": inst.vhat, "error |1 - vhat/v|": inst.errors,
                           "arrival time": times, "P(hired)": res.hire_probs})
        df.index.name = "candidate"
        df["role"] = ["ihat (top predicted)" if i == inst.i_hat else "" for i in range(inst.n)]
        df.loc[inst.i_star, "role"] = (df.loc[inst.i_star, "role"] + " true best").strip()
        st.dataframe(df.style.format(precision=3), width="stretch")

# ============================================================================ 2. many instances
with tab_many:
    st.write("Run several algorithms over many generated instances at each error level. The plot shows the "
             "**lowest score found** at each eps: an empirical worst case over these instances, not the true "
             "competitive ratio (which is a minimum over every possible instance).")
    a, b, c = st.columns(3)
    with a:
        algs = st.multiselect("Algorithms", list(ALGORITHMS), default=list(ALGORITHMS)[:3] + [list(ALGORITHMS)[4]])
        gens = st.multiselect("Families", list(GENERATORS), default=list(GENERATORS)[:2])
    with b:
        n_m = st.slider("n", 2, 30, 6, key="many_n")
        e_lo, e_hi = st.slider("eps range", 0.0, 0.99, (0.0, 0.95), 0.01)
        n_eps = st.slider("eps levels", 2, 25, 10)
    with c:
        per = st.slider("Instances per family and eps", 1, 50, 5)
        samples = st.slider("Arrival orders per instance (Monte Carlo, n > 6)", 200, 10000, 1000, 100)
        seed_m = st.number_input("Seed", 0, 10**6, 0, key="many_seed")
    work = len(algs) * len(gens) * n_eps * per * (samples * n_m if n_m > 6 else 1)
    if n_m > 6 and work > MAX_WORK * 20:
        st.warning("That is a lot of work for a live run; reduce the sample count, instances or eps levels.")
    if st.button("Run", key="many_run") and algs and gens:
        rows = []
        bar = st.progress(0.0)
        eps_grid = np.linspace(e_lo, e_hi, n_eps)
        total = len(eps_grid) * len(gens) * per
        done = 0
        for ei, e in enumerate(eps_grid):
            for gl in gens:
                g = GENERATORS[gl]
                for j in range(per):
                    try:
                        inst = make_instance(g, n_m, float(e), int(seed_m) * 100003 + ei * 1009 + j)
                    except (ValueError, AssertionError):
                        continue
                    for al in algs:
                        alg = make_alg(al)
                        est, how = score(alg, inst, samples, int(seed_m) + j)
                        rows.append({"algorithm": alg.name, "family": g, "eps": round(float(e), 4),
                                     "score": est.mean, "lo": est.lo, "hi": est.hi, "method": est.method,
                                     "P(hire true best)": est.p_best})
                    done += 1
                    bar.progress(done / total)
        st.session_state["many"] = pd.DataFrame(rows)
    if "many" in st.session_state and len(st.session_state["many"]):
        df = st.session_state["many"]
        agg = df.groupby(["algorithm", "eps"]).score.agg(["min", "mean", "max"]).reset_index()
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for name, gdf in agg.groupby("algorithm"):
            ax.plot(gdf.eps, gdf["min"], marker="o", ms=3, label=f"{name} (worst found)")
        xs = np.linspace(0, max(1e-3, df.eps.max()), 200)
        ax.plot(xs, robust_curve(xs), "k--", lw=1, label="(1-eps)/(1+eps)")
        for val, lab, col in [(1 / math.e, "1/e", "0.4"), (0.262, "0.262", "tab:purple"),
                              (0.221, "0.221", "tab:brown"), (0.215, "0.215", "tab:gray")]:
            ax.axhline(val, color=col, ls=":", lw=1)
            ax.text(xs[-1], val, f" {lab}", va="center", fontsize=8, color=col)
        ax.set_xlabel("eps (max prediction error)"); ax.set_ylabel("E[ALG] / best value")
        ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="lower left")
        ax.set_title("Empirical worst over generated instances (not the competitive ratio)", fontsize=10)
        st.pyplot(fig); plt.close(fig)
        st.subheader("Per algorithm, all instances")
        summ = df.groupby("algorithm").score.agg(cases="count", mean="mean", worst="min", best="max")
        summ["stated constant"] = [CLAIMED.get(a) for a in summ.index]
        st.dataframe(summ.style.format(precision=4), width="stretch")
        st.download_button("Download all rows (CSV)", df.to_csv(index=False), "many_instances.csv")

# ============================================================================ 3. switch analysis
with tab_switch:
    st.write("For algorithms that can stop trusting the predictions: how often they switch, who triggers the "
             "switch, and the score compared with staying in prediction mode (`ratio_without_switch` = "
             "value of ihat / best value). Reported neutrally; a switch is not labeled good or bad here.")
    a, b = st.columns(2)
    with a:
        salgs = st.multiselect("Algorithms", SWITCHING, default=SWITCHING, key="sw_algs")
        sgen = GENERATORS[st.selectbox("Family", list(GENERATORS), index=4, key="sw_gen")]
        sn = st.slider("n", 2, 100, 50, key="sw_n")
    with b:
        serr = st.slider("eps", 0.0, 0.99 if sgen in NEEDS_ERR_BELOW_1 else 3.0, 0.9, 0.01, key="sw_err")
        sinst = st.slider("Instances", 1, 100, 20, key="sw_inst")
        sruns = st.slider("Arrival orders per instance", 1, 200, 50, key="sw_runs")
    if st.button("Run", key="sw_run") and salgs:
        rows = []
        for j in range(sinst):
            try:
                inst = make_instance(sgen, sn, serr, 7000 + j)
            except (ValueError, AssertionError) as ex:
                st.error(str(ex)); break
            for al in salgs:
                rows += rows_for_instance(make_alg(al), inst, sruns, 9000 + j, prefix="web",
                                          generator=inst.name, batch_id=j)
        st.session_state["sw"] = rows
    if st.session_state.get("sw"):
        st.markdown(switch_report(st.session_state["sw"], "(live run)"))
        st.download_button("Download switch log (CSV, shared schema)",
                           pd.DataFrame(st.session_state["sw"]).to_csv(index=False), "switch_log_web.csv")

# ============================================================================ 4. prophet
with tab_prophet:
    st.write("**Stochastic benchmark, E[ALG]/E[max].** This is a different setting from the other tabs: each "
             "candidate's value is drawn from its own known distribution (LogNormal with spread sigma). The "
             "prophet rule knows the distributions and hires the first value above the median of the maximum. "
             "The prediction-based algorithms get one point prediction per candidate from the same "
             "distribution. Scores here are E[ALG]/E[max], not worst-case competitive ratios, so they are "
             "never plotted against the bounds from the other tabs.")
    a, b = st.columns(2)
    with a:
        pn = st.slider("n", 2, 50, 10, key="pr_n")
        psig = st.slider("sigma (spread; larger = weaker predictor)", 0.05, 2.0, 0.5, 0.05, key="pr_sig")
        point = st.selectbox("Point prediction given to the algorithms", ["mean", "median", "sample"])
    with b:
        palgs = st.multiselect("Algorithms besides prophet", list(ALGORITHMS),
                               default=[list(ALGORITHMS)[0], list(ALGORITHMS)[1], list(ALGORITHMS)[4]], key="pr_algs")
        pdraws = st.slider("Value draws", 200, 5000, 1000, 100)
        pseed = st.number_input("Seed", 0, 10**6, 0, key="pr_seed")
    if st.button("Run", key="pr_run"):
        fam = G.stochastic_from_dists(pn, psig, np.random.default_rng(int(pseed)), point=point)
        recs = []
        for alg in [Prophet()] + [make_alg(x) for x in palgs]:
            r = stochastic(alg, fam, pdraws, int(pseed) + 1)
            recs.append({"algorithm": alg.name, "E[ALG]/E[max]": r.ratio_to_emax, "95% CI low": r.lo,
                         "95% CI high": r.hi, "switch rate": r.switch_rate})
        st.session_state["pr"] = (pd.DataFrame(recs), fam.dist_source)
    if "pr" in st.session_state:
        df, src = st.session_state["pr"]
        st.dataframe(df.style.format(precision=4), width="stretch")
        st.caption(f"Distribution source: {src}")

# ============================================================================ 5. real data
with tab_real:
    st.write("Results on real data (Azure LLM trace, Manifold markets). These are precomputed by "
             "`experiments/real_data/run_all.py`; the raw data and LightGBM training are not run here.")
    rd = os.path.join(ROOT, "results", "real_data")
    path = os.path.join(rd, "REPORT.md")
    if os.path.exists(path):
        st.markdown(open(path).read())
        pb = os.path.join(rd, "per_batch.csv")
        if os.path.exists(pb):
            with st.expander("Per-batch results table"):
                st.dataframe(pd.read_csv(pb), width="stretch")
    else:
        st.info("No precomputed real-data results found in results/real_data/.")

# ============================================================================ 6. about
with tab_about:
    st.markdown(f"""
**The problem.** n candidates arrive one at a time at uniformly random times in [0, 1]. On arrival you see a
candidate's true value and must hire or reject on the spot. Before anyone arrives you know a prediction of every
value. eps = max over candidates of |1 - prediction / value|.

**ROSP vs COSP.** In ROSP (random order) every arrival time is random. In COSP (chosen order) the algorithm may fix
arrival times; Karisani et al.'s COSP algorithm schedules ihat, the top-predicted candidate, at time beta.

**Algorithm 1 (Karisani et al.).** Trust the predictions and wait for ihat. If a candidate's prediction error
exceeds theta, switch to secretary mode: observe until tau, then hire the first candidate better than everyone
seen so far (with probabilities gamma and delta for ihat in specific situations).

**How scores are computed.** For n <= 6 the score is exact (all arrival-order cases enumerated). For larger n it is
Monte Carlo with a 95% confidence interval. Coin flips are handled as exact expectations.

**Sources.** Karisani et al., arXiv 2601.07482; Fujii and Yoshida, arXiv 2306.08340.
""")
