"""Task 3: why do real batches score far above 1/e? One command:

    .venv/bin/python experiments/task3/run_task3.py          # data seeds 0..9, a few minutes

Everything for Dynkin (cutoff 1/e) is exact: under random order the rule hires the rank-j
candidate with probability P_j(n, tau) (secretary.evaluate.cutoff_rank_probs), so a batch's
expected ratio is sum_j P_j v_(j) / v_(1). Test batches of the Meeting 4 split (54 markets x 100
candidates, 120 LLM hours x 500 sampled requests per data seed).

Parts (outputs in results/task3/):
  1. decomposition.csv   ratio = P_1 + sum_{j>=2} P_j v_(j)/v_(1): the best-hire term vs the
                         credit for hiring someone else; rank weights P_j.
  2. batch_features.csv  per batch: ratio, real-order ratio and best hire, within 90/95% of the
                         best, top-two gap, mean/max, Hill tail index, near-ties at the max.
     regression.csv      OLS of the batch ratio on the features, bootstrap over batches.
  3. synthetic.csv       Dynkin on i.i.d. draws (uniform, exponential, lognormal, Pareto, and
                         each dataset's pooled test values), n = 100 and 500.
  4. order.csv           order as in the data minus random-order expectation, paired.
  5. by_n.csv            ratio, P(hire anyone) and quality of the hire vs batch size, from
                         random subsamples of each batch.
  fig_synthetic.png, fig_by_n.png, meta.json
"""
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary import realdata as R                     # noqa: E402
from secretary.evaluate import cutoff_rank_probs        # noqa: E402

OUT = os.path.join(ROOT, "results", "task3")
TAU = 1 / math.e
SEEDS = list(range(10))
SUB_SEED = 3030
N_SUB = 200                      # random subsamples per batch and size
SIZES = {"markets": [5, 10, 25, 50, 100], "llm": [5, 10, 25, 50, 100, 250, 500]}
SYN_DRAWS = 4000


def hill_alpha(v, k):
    x = np.sort(v)[::-1]
    h = np.mean(np.log(x[:k] / x[k]))
    return 1.0 / h if h > 0 else np.inf


def real_order(v, t, tau=TAU):
    """Dynkin on the order as in the data: (value hired, hired the best?)."""
    o = np.argsort(t)
    best_seen = -np.inf
    for i in o:
        if t[i] > tau and v[i] > best_seen:
            return v[i], float(v[i] == v.max())
        best_seen = max(best_seen, v[i])
    return 0.0, 0.0


def batch_rows(seed):
    warnings.filterwarnings("ignore")
    data = R.load_all(seed=seed, with_llm=True)
    rows = []
    for ds in ("markets", "llm"):
        b = data["manifold" if ds == "markets" else "llm"]
        test = b[~b.is_train]
        for bt, g in test.groupby("batch", sort=True):
            v, t = g.actual.values.astype(float), g.t.values.astype(float)
            n = len(v)
            s = np.sort(v)[::-1]
            P = cutoff_rank_probs(n, TAU)
            rv, rb = real_order(v, t)
            rows.append(dict(
                dataset=ds, seed=seed, batch=bt, n=n, vmax=s[0],
                ratio=float(P @ s) / s[0], p_best=float(P[0]),
                credit_non_best=float(P[1:] @ s[1:]) / s[0],
                real_ratio=rv / s[0], real_best=rb, real_zero=float(rv == 0),
                within90=int(np.sum(s >= 0.9 * s[0])), within95=int(np.sum(s >= 0.95 * s[0])),
                near_ties=int(np.sum(s >= (1 - 1e-4) * s[0])),
                gap12=1 - s[1] / s[0], mean_over_max=float(s.mean() / s[0]),
                hill=hill_alpha(v, max(5, n // 10)),
                spearman_t_v=float(pd.Series(v).rank().corr(pd.Series(t).rank())),
                sorted_values=s))
    return rows


def regression(df, feats, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = df[feats].values
    mu, sd = X.mean(0), X.std(0)
    Z = np.column_stack([np.ones(len(df)), (X - mu) / sd])
    y = df.ratio.values
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    r2 = 1 - np.sum((y - Z @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
    keys = df.batch.values
    ub = np.unique(keys)
    idx = {k: np.where(keys == k)[0] for k in ub}
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[k] for k in rng.choice(ub, len(ub))])
        boots.append(np.linalg.lstsq(Z[pick], y[pick], rcond=None)[0])
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    out = [dict(term="intercept", coef=beta[0], lo=lo[0], hi=hi[0])]
    out += [dict(term=f, coef=beta[i + 1], lo=lo[i + 1], hi=hi[i + 1]) for i, f in enumerate(feats)]
    single = {}
    for f in feats:
        z = np.column_stack([np.ones(len(df)), df[f].values])
        b = np.linalg.lstsq(z, y, rcond=None)[0]
        single[f] = 1 - np.sum((y - z @ b) ** 2) / np.sum((y - y.mean()) ** 2)
    return out, r2, single


def synthetic(pooled):
    from scipy import stats
    rng = np.random.default_rng(77)
    fams = [("uniform", lambda n: rng.random(n)), ("exponential", lambda n: rng.exponential(size=n))]
    fams += [(f"lognormal_s{s}", (lambda s: lambda n: rng.lognormal(0, s, n))(s)) for s in (0.25, 0.5, 1.0, 2.0)]
    fams += [(f"pareto_a{a}", (lambda a: lambda n: stats.pareto.rvs(a, size=n, random_state=rng))(a))
             for a in (1.1, 1.5, 2.0, 3.0, 5.0)]
    fams += [(f"empirical_{ds}", (lambda x: lambda n: rng.choice(x, n, replace=True) + 1e-9 * rng.random(n))(x))
             for ds, x in pooled.items()]
    rows = []
    for n in (100, 500):
        P = cutoff_rank_probs(n, TAU)
        for name, draw in fams:
            r, w90, gap = [], [], []
            for _ in range(SYN_DRAWS):
                s = np.sort(draw(n))[::-1]
                r.append(P @ s / s[0]); w90.append(np.sum(s >= 0.9 * s[0])); gap.append(1 - s[1] / s[0])
            r = np.array(r)
            rows.append(dict(family=name, n=n, ratio=r.mean(), ratio_se=r.std(ddof=1) / np.sqrt(len(r)),
                             within90=np.mean(w90), gap12=np.mean(gap), draws=SYN_DRAWS))
    return pd.DataFrame(rows)


def by_n(df):
    rng = np.random.default_rng(SUB_SEED)
    rows = []
    for ds, g in df[df.seed == 0].groupby("dataset"):
        for k in SIZES[ds]:
            P = cutoff_rank_probs(k, TAU)
            r = []
            for s in g.sorted_values:
                for _ in range(N_SUB if k < len(s) else 1):
                    x = np.sort(rng.choice(s, k, replace=False))[::-1]
                    r.append(P @ x / x[0])
            r = np.array(r)
            rows.append(dict(dataset=ds, n=k, ratio=r.mean(), ratio_se=r.std(ddof=1) / np.sqrt(len(r)),
                             p_best=P[0], p_hire=P.sum(), quality_given_hire=r.mean() / P.sum(),
                             subsamples=len(r)))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = [r for rs in ex.map(batch_rows, SEEDS) for r in rs]
    df = pd.DataFrame(rows)
    df.drop(columns="sorted_values").to_csv(os.path.join(OUT, "batch_features.csv"), index=False)

    # 1. decomposition
    dec = []
    for ds, g in df.groupby("dataset"):
        n = int(g.n.iloc[0])
        P = cutoff_rank_probs(n, TAU)
        dec.append(dict(dataset=ds, n=n, ratio=g.ratio.mean(), p_best=P[0], p_hire=P.sum(),
                        p_hire_non_best=P[1:].sum(), credit_non_best=g.credit_non_best.mean(),
                        quality_of_non_best_hire=g.credit_non_best.mean() / P[1:].sum(),
                        P2=P[1], P3=P[2], P4=P[3], P5=P[4], share_of_P_in_top5=P[:5].sum() / P.sum(),
                        real_ratio=g.real_ratio.mean(), real_best=g.real_best.mean(),
                        real_zero=g.real_zero.mean()))
    dec = pd.DataFrame(dec)
    dec.to_csv(os.path.join(OUT, "decomposition.csv"), index=False)

    # 2. features and regression (per dataset and pooled)
    feats = ["within90", "gap12", "mean_over_max", "log_hill", "near_ties"]
    df["log_hill"] = np.log(np.clip(df.hill, 1e-6, 1e6))
    reg_rows = []
    for ds, g in list(df.groupby("dataset")) + [("both", df)]:
        g = g.assign(batch=g.dataset + ":" + g.batch.astype(str))
        f = [x for x in feats if g[x].std() > 0]
        coefs, r2, single = regression(g, f)
        for c in coefs:
            reg_rows.append(dict(dataset=ds, r2=r2, single_feature_r2=single.get(c["term"], np.nan), **c))
    pd.DataFrame(reg_rows).to_csv(os.path.join(OUT, "regression.csv"), index=False)

    # 3. synthetic
    pooled = {ds: np.concatenate(g[g.seed == 0].sorted_values.values) for ds, g in df.groupby("dataset")}
    syn = synthetic(pooled)
    syn.to_csv(os.path.join(OUT, "synthetic.csv"), index=False)

    # 4. order effects (paired over batches, seeds kept together)
    from secretary.stats import paired_bootstrap
    order = []
    for ds, g in df.groupby("dataset"):
        g = g.assign(batch=g.batch.astype(str))
        a = pd.DataFrame(dict(batch=g.batch, seed=g.seed, value=g.real_ratio * g.vmax, p_best=g.real_best, vmax=g.vmax))
        b = pd.DataFrame(dict(batch=g.batch, seed=g.seed, value=g.ratio * g.vmax, p_best=g.p_best, vmax=g.vmax))
        for met in ("ratio_of_sums", "mean_batch_ratio", "p_best"):
            order.append(dict(dataset=ds, **paired_bootstrap(a, b, met, key=("batch", "seed"), n_boot=4000)))
        order.append(dict(dataset=ds, metric="spearman(time, value) mean", diff=g.spearman_t_v.mean(),
                          lo=np.percentile(g.spearman_t_v, 2.5), hi=np.percentile(g.spearman_t_v, 97.5)))
    pd.DataFrame(order).to_csv(os.path.join(OUT, "order.csv"), index=False)

    # 5. batch size
    bn = by_n(df)
    bn.to_csv(os.path.join(OUT, "by_n.csv"), index=False)

    figures(df, syn, bn)
    json.dump({"seeds": SEEDS, "tau": TAU, "sub_seed": SUB_SEED, "n_sub": N_SUB, "syn_draws": SYN_DRAWS,
               "synthetic_seed": 77, "runtime_s": time.time() - t0}, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(dec.round(4).T.to_string())
    print(pd.DataFrame(reg_rows).round(4).to_string())
    print(syn.round(4).to_string())
    print(pd.DataFrame(order).round(4).to_string())
    print(bn.round(4).to_string())
    print(df.groupby("dataset")[["ratio", "within90", "within95", "near_ties", "gap12", "mean_over_max", "hill",
                                 "real_ratio", "real_best", "real_zero"]].mean().round(4).T.to_string())


def figures(df, syn, bn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n, mk in ((100, "o"), (500, "s")):
        s = syn[syn.n == n]
        ax.scatter(s.gap12, s.ratio, marker=mk, facecolors="none", edgecolors="0.4", label=f"i.i.d. families, n = {n}")
        for _, r in (s.iterrows() if n == 500 else []):
            ax.annotate(r.family.replace("empirical_", "emp. "), (r.gap12, r.ratio), fontsize=6, xytext=(3, 2),
                        textcoords="offset points", color="0.35")
    for ds, c in (("markets", "tab:blue"), ("llm", "tab:orange")):
        g = df[df.dataset == ds]
        ax.scatter(g.gap12, g.ratio, s=6, alpha=0.25, color=c)
        ax.scatter([g.gap12.mean()], [g.ratio.mean()], s=90, color=c, edgecolors="k", label=f"real {ds} (mean; dots = batches)")
    ax.axhline(1 / math.e, ls=":", color="k", lw=1)
    ax.axhline(1 - 1 / math.e, ls="--", color="k", lw=1)
    ax.text(0.98, 1 / math.e + 0.01, "1/e (worst case)", ha="right", fontsize=7, transform=ax.get_yaxis_transform())
    ax.text(0.98, 1 - 1 / math.e + 0.01, "1 - 1/e = P(hire anyone)", ha="right", fontsize=7, transform=ax.get_yaxis_transform())
    ax.set_xscale("symlog", linthresh=0.001)
    ax.set_xlim(left=0)
    ax.set_xlabel("gap between best and second best, 1 - v(2)/v(1)")
    ax.set_ylabel("Dynkin E[value]/max, random order (average ratio)")
    ax.set_title("Dynkin's average ratio vs top-two gap (not a worst-case ratio)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_synthetic.png"), dpi=150)
    fig, ax = plt.subplots(figsize=(8, 4))
    for ds, c in (("markets", "tab:blue"), ("llm", "tab:orange")):
        g = bn[bn.dataset == ds]
        ax.errorbar(g.n, g.ratio, yerr=1.96 * g.ratio_se, marker="o", color=c, label=f"{ds}: E[value]/max")
        ax.plot(g.n, g.quality_given_hire, marker="x", ls="--", color=c, label=f"{ds}: quality given a hire")
    ax.plot(bn.n.unique(), [cutoff_rank_probs(int(k), TAU)[0] for k in bn.n.unique()], "k:", label="P(hire the best)")
    ax.set_xscale("log")
    ax.set_xlabel("batch size n (random subsamples of real batches)")
    ax.set_ylabel("average over batches")
    ax.set_ylim(0.3, 1.02)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("Dynkin (1/e) on subsampled real batches", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_by_n.png"), dpi=150)


if __name__ == "__main__":
    main()
