"""Task 1: why does Algorithm 1 beat Dynkin on real data? One command:

    .venv/bin/python experiments/task1/run_ablation.py            # seeds 0..9
    .venv/bin/python experiments/task1/run_ablation.py --seeds 0 1  # quick

Variants (all scored per batch as the expectation over random arrival orders; cutoff rules
exactly, the rest with N_ORDERS common random orders per batch, the same orders for every
variant; plus the realized value in the order as given in the data):
  D_e   Dynkin, cutoff 1/e
  D_33  Dynkin, cutoff 0.33 (Algorithm 1's tau)
  Dm    Dynkin, cutoff 0.33, on the same random orders as F, B, C (for paired differences)
  F     Algorithm 1 forced into secretary mode from t = 0 (never trusts predictions), with the
        delta coin on ihat
  B     Algorithm 1 with gamma = delta = 1 (no coins on ihat)
  C     Algorithm 1 as published (ROSP: theta .63, tau .33, gamma .34, delta .66)
Attribution (paired over the same batches and seeds, bootstrap over batches):
  cutoff      D_33 - D_e
  coins       F - Dm            (coin on ihat, pure secretary mode; same orders)
  prediction  C - F             (prediction mode before the switch, switch timing)
  total       C - D_e
  alternative order: B - D_33 (prediction phase without coins), C - B (coins in the full rule)
Also: the cutoff sweep tau = 0.05..0.60 (exact), with tau chosen on HISTORY batches and
reported on test batches; switch-log splits for C (seed 0); switch-log rows in the shared
schema for the order in the data (results/switch_log/real_task1_*.csv).
Outputs: results/task1/*.csv, fig_cutoff_sweep.png, meta.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary import realdata as R                                     # noqa: E402
from secretary.algorithms import Karisani                               # noqa: E402
from secretary.core import Instance, run                                # noqa: E402
from secretary.evaluate import cutoff_expected, cutoff_rank_probs       # noqa: E402
from secretary.stats import paired_bootstrap                            # noqa: E402
from secretary.switchlog import row_for_run, write_csv                  # noqa: E402

OUT = os.path.join(ROOT, "results", "task1")
PRED = {"markets": "pred_provided", "llm": "pred_lgbm"}
TAU_E = 1 / math.e
P = dict(theta=0.63, tau=0.33, gamma=0.34, delta=0.66)
TAUS = np.array(sorted(set(np.round(np.arange(0.05, 0.6001, 0.01), 2).tolist()) | {TAU_E}))
ORDER_SEED = 2026


def variants():
    from secretary.algorithms import Dynkin
    return {"Dm": Dynkin(0.33),
            "F": Karisani(**P, force_secretary=True),
            "B": Karisani(P["theta"], P["tau"], 1.0, 1.0, name="karisani_rosp_nocoins"),
            "C": Karisani(**P)}


def dynkin_real(v, t, tau):
    seen = -np.inf
    for i in np.argsort(t):
        if t[i] > tau and v[i] > seen:
            return float(v[i]), float(v[i] == v.max())
        seen = max(seen, v[i])
    return 0.0, 0.0


def batch_rows(seed, ds, bt, v, vh, t, n_orders, rng, detail):
    vmax, ib, ih = v.max(), int(np.argmax(v)), int(np.argmax(vh))
    n = len(v)
    rank = np.empty(n, int)
    rank[np.argsort(-v)] = np.arange(1, n + 1)
    inst = Instance(v, vh)
    rows = []
    for name, tau in (("D_e", TAU_E), ("D_33", 0.33)):
        c = cutoff_expected(v, tau)
        rv, rb = dynkin_real(v, t, tau)
        rows.append(dict(variant=name, value=c["value"], p_best=c["p_best"], p_hire=c["p_hire"],
                         real_value=rv, real_p_best=rb, real_p_hire=float(rv > 0)))
    times = rng.random((n_orders, n))
    algs = variants()
    acc = {k: np.zeros((n_orders, 3)) for k in algs}
    for k in range(n_orders):
        for name, alg in algs.items():
            r = run(alg, inst, times[k])
            acc[name][k] = (r.expected_value, r.hire_probs[ib], r.hire_probs.sum())
            if name == "C" and detail is not None:
                sw, tM, trig = alg.switch_info()
                detail.append(dict(seed=seed, dataset=ds, batch=bt, order=k, ratio=r.expected_value / vmax,
                                   ratio_without_switch=v[ih] / vmax, switched=int(sw),
                                   t_switch=tM if sw else np.nan,
                                   ihat_hired_in_prediction_mode=int((not sw) or times[k][ih] < tM),
                                   trigger_top10=int(sw and rank[trig] <= math.ceil(n / 10)),
                                   trigger_rank=rank[trig] if sw else np.nan))
    for name, alg in algs.items():
        rr = run(alg, inst, t)
        m = acc[name].mean(axis=0)
        rows.append(dict(variant=name, value=m[0], p_best=m[1], p_hire=m[2],
                         real_value=rr.expected_value, real_p_best=rr.hire_probs[ib],
                         real_p_hire=rr.hire_probs.sum()))
    for r in rows:
        r.update(seed=seed, dataset=ds, batch=bt, n=n, vmax=vmax)
    return rows


def sweep_rows(seed, ds, b):
    out = []
    for split, g in (("history", b[b.is_train]), ("test", b[~b.is_train])):
        groups = [np.sort(x.actual.values)[::-1] for _, x in g.groupby("batch", sort=True)]
        ns = {len(x) for x in groups}
        probs = {(n, tau): cutoff_rank_probs(n, tau) for n in ns for tau in TAUS}
        for tau in TAUS:
            val = np.array([probs[(len(x), tau)] @ x for x in groups])
            mx = np.array([x[0] for x in groups])
            pb = np.array([probs[(len(x), tau)][0] for x in groups])
            out.append(dict(seed=seed, dataset=ds, split=split, tau=tau, ratio_of_sums=val.sum() / mx.sum(),
                            mean_batch_ratio=float(np.mean(val / mx)), p_best=float(pb.mean()),
                            p_hire=float(np.mean([probs[(len(x), tau)].sum() for x in groups]))))
    return out


def attribution(df, kind):
    """kind '' = expectation over random orders, 'real_' = order as in the data."""
    def sub(vn):
        g = df[df.variant == vn][["seed", "batch", "vmax", f"{kind}value", f"{kind}p_best"]]
        return g.rename(columns={f"{kind}value": "value", f"{kind}p_best": "p_best"})
    comps = [("cutoff (D_33 - D_e)", "D_33", "D_e"), ("coins, secretary mode (F - Dm)", "F", "Dm"),
             ("prediction phase and switch timing (C - F)", "C", "F"), ("total (C - D_e)", "C", "D_e"),
             ("alt: prediction phase, no coins (B - Dm)", "B", "Dm"), ("alt: coins in full rule (C - B)", "C", "B")]
    out = []
    for ds in df.dataset.unique():
        d = df[df.dataset == ds]
        for label, a, b in comps:
            for metric in ("ratio_of_sums", "mean_batch_ratio", "p_best"):
                r = paired_bootstrap(sub_ds(d, a, kind), sub_ds(d, b, kind), metric, key=("seed", "batch"),
                                     n_boot=4000)
                out.append(dict(dataset=ds, order="random (expected)" if kind == "" else "as in data",
                                component=label, **r))
    return pd.DataFrame(out)


def sub_ds(d, vn, kind):
    g = d[d.variant == vn][["seed", "batch", "vmax", f"{kind}value", f"{kind}p_best"]]
    return g.rename(columns={f"{kind}value": "value", f"{kind}p_best": "p_best"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--orders", type=int, default=300)
    ap.add_argument("--orders-seed0", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    rows, sweep, detail = [], [], []
    for seed in a.seeds:
        data = R.load_all(seed=seed, with_llm=True)
        rng = np.random.default_rng(ORDER_SEED + seed)
        for ds, b in (("markets", data["manifold"]), ("llm", data["llm"])):
            pcol = PRED[ds]
            nord = a.orders_seed0 if seed == 0 else a.orders
            log = []
            for bt, g in b[~b.is_train].groupby("batch", sort=True):
                v, vh, t = g.actual.values, g[pcol].values, g.t.values
                rows += batch_rows(seed, ds, bt, v, vh, t, nord, rng, detail if seed == 0 else None)
                if seed == 0:
                    log.append(row_for_run(Karisani(**P), Instance(v, vh), t, run_id=f"task1:{ds}:{bt}",
                                           dataset_or_generator=f"real_{ds}_{pcol}", batch_id=bt, seed=seed))
            if seed == 0:
                write_csv(log, os.path.join(ROOT, "results", "switch_log", f"real_task1_{ds}.csv"))
            sweep += sweep_rows(seed, ds, b)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "by_batch.csv"), index=False)
        print(f"seed {seed} done, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    sw = pd.DataFrame(sweep)
    sw.to_csv(os.path.join(OUT, "cutoff_sweep.csv"), index=False)
    pd.DataFrame(detail).to_csv(os.path.join(OUT, "switch_detail_seed0.csv"), index=False)
    att = pd.concat([attribution(df, ""), attribution(df, "real_")])
    att.to_csv(os.path.join(OUT, "attribution.csv"), index=False)
    # per-variant three metrics + p_hire, mean over seeds
    summ = []
    for (ds, vn), g in df.groupby(["dataset", "variant"]):
        for kind, lab in (("", "random (expected)"), ("real_", "as in data")):
            per = g.groupby("seed").apply(lambda x: pd.Series({
                "ratio_of_sums": x[f"{kind}value"].sum() / x.vmax.sum(),
                "mean_batch_ratio": (x[f"{kind}value"] / x.vmax).mean(),
                "p_best": x[f"{kind}p_best"].mean(), "p_hire": x[f"{kind}p_hire"].mean()}))
            m = per.mean()
            summ.append(dict(dataset=ds, variant=vn, order=lab, seeds=len(per), **m.to_dict(),
                             quality_given_hire=m["mean_batch_ratio"] / m["p_hire"] if m["p_hire"] > 0 else np.nan))
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "variant_summary.csv"), index=False)
    # tau chosen on history batches, evaluated on test
    best = []
    for ds, g in sw.groupby("dataset"):
        h = g[g.split == "history"].groupby("tau").ratio_of_sums.mean()
        te = g[g.split == "test"].groupby("tau")[["ratio_of_sums", "p_best", "p_hire"]].mean()
        tau_star = float(h.idxmax())
        best.append(dict(dataset=ds, tau_star_from_history=tau_star, history_ratio_at_tau_star=float(h.max()),
                         test_ratio_at_tau_star=float(te.loc[tau_star, "ratio_of_sums"]),
                         test_ratio_at_1e=float(te.loc[TAU_E, "ratio_of_sums"]),
                         test_ratio_at_033=float(te.loc[0.33, "ratio_of_sums"]),
                         test_tau_argmax=float(te.ratio_of_sums.idxmax())))
    pd.DataFrame(best).to_csv(os.path.join(OUT, "cutoff_best.csv"), index=False)
    # switch splits for C, seed 0
    det = pd.DataFrame(detail)
    if len(det):
        det["group"] = np.where(det.switched == 0, "no switch",
                                np.where(det.t_switch <= P["tau"], "switch before tau", "switch after tau"))
        det["trigger"] = np.where(det.switched == 0, "-", np.where(det.trigger_top10 == 1, "top 10%", "not top 10%"))
        grp = (det.groupby(["dataset", "group", "trigger"])
               .agg(orders=("ratio", "size"), ratio=("ratio", "mean"), ratio_without_switch=("ratio_without_switch", "mean"),
                    ihat_hired_in_prediction_mode=("ihat_hired_in_prediction_mode", "mean")).reset_index())
        tot = det.groupby("dataset").size()
        grp["share_of_orders"] = grp.apply(lambda r: r.orders / tot[r.dataset], axis=1)
        grp.to_csv(os.path.join(OUT, "switch_groups_seed0.csv"), index=False)
        overall = det.groupby("dataset").agg(switch_rate=("switched", "mean"),
                                             ihat_hired_in_prediction_mode=("ihat_hired_in_prediction_mode", "mean"),
                                             switch_after_tau=("t_switch", lambda x: float(np.mean(x > P["tau"]))),
                                             median_t_switch=("t_switch", "median")).reset_index()
        overall.to_csv(os.path.join(OUT, "switch_overall_seed0.csv"), index=False)
    fig(sw, best)
    json.dump({"seeds": a.seeds, "orders": a.orders, "orders_seed0": a.orders_seed0, "order_seed": ORDER_SEED,
               "params": P, "predictors": PRED, "taus": TAUS.tolist(), "runtime_s": time.time() - t0},
              open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    print(pd.DataFrame(summ).round(4).to_string())
    print(att[att.metric == "ratio_of_sums"].round(4).to_string())
    print(pd.DataFrame(best).to_string())


def fig(sw, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ds in zip(axes, ("markets", "llm")):
        g = sw[(sw.dataset == ds) & (sw.split == "test")]
        per = g.pivot_table(index="tau", columns="seed", values="ratio_of_sums")
        m, s = per.mean(axis=1), per.std(axis=1) / np.sqrt(per.shape[1])
        ax.plot(m.index, m.values, color="tab:blue", label="Dynkin value ratio (ratio of sums)")
        ax.fill_between(m.index, m - 1.96 * s, m + 1.96 * s, color="tab:blue", alpha=0.2)
        pb = g.groupby("tau").p_best.mean()
        ax.plot(pb.index, pb.values, color="tab:green", label="P(hire the best)")
        ax.plot(TAUS, 1 - TAUS, "k--", lw=1, label="1 - tau = P(hire anyone)")
        for x, lab in ((TAU_E, "1/e"), (0.33, "0.33")):
            ax.axvline(x, color="0.6", ls=":", lw=1)
            ax.text(x, 0.05, f" {lab}", fontsize=8, color="0.4")
        b = [r for r in best if r["dataset"] == ds][0]
        ax.axvline(b["tau_star_from_history"], color="tab:red", lw=1)
        ax.text(b["tau_star_from_history"], 0.03, f" tau* (history) = {b['tau_star_from_history']:.2f}", fontsize=8,
                color="tab:red")
        ax.set_title(f"{'Prediction markets' if ds == 'markets' else 'LLM requests'}: test batches, "
                     f"seeds {sorted(sw.seed.unique())[0]}-{sorted(sw.seed.unique())[-1]}", fontsize=10)
        ax.set_xlabel("cutoff tau"); ax.set_ylim(0, 1)
    axes[0].set_ylabel("expected over random orders, mean over batches")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_cutoff_sweep.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
