"""Summary tables over many test cases.

algorithm_table: per algorithm, mean ratio with 95% CI and sample count, empirical worst and
    best, and the claimed bound (worst-case axis: E[ALG]/v*).
switch_report: from switch-log rows (shared schema). Neutral wording only.
stochastic_table: prophet and the learning-augmented algorithms as E[ALG]/E[max], labeled as a
    stochastic benchmark, with the distribution source.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np

Z95 = 1.959963984540054


def _ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = Z95 * float(x.std(ddof=1)) / math.sqrt(len(x))
    return m, m - h, m + h


def algorithm_table(records: list) -> str:
    """records: dicts with algorithm, estimate, claimed_bound (optional)."""
    by = defaultdict(list)
    for r in records:
        by[r["algorithm"]].append(r)
    out = ["| algorithm | cases | mean E[ALG]/v* (95% CI over cases) | empirical worst | empirical best |",
           "|---|---|---|---|---|"]
    for a, rs in by.items():
        x = [float(r["estimate"]) for r in rs]
        m, lo, hi = _ci(x)
        out.append(f"| {a} | {len(x)} | {m:.4f} [{lo:.4f}, {hi:.4f}] | {min(x):.4f} | {max(x):.4f} |")
    return "\n".join(out)


def read_switch_log(path: str) -> list:
    with open(path) as f:
        return list(csv.DictReader(f))


def switch_report(rows: list, label: str = "") -> str:
    """Switch rate; share of switches triggered by top-10% candidates vs others; share where the
    trigger could beat ihat; mean ratio vs mean ratio_without_switch in each group (95% CI)."""
    by = defaultdict(list)
    for r in rows:
        by[r["algorithm"]].append(r)
    out = [f"Switch report {label}".strip(), "",
           "| algorithm | runs | switch rate | top-10% trigger share | could-beat-ihat share |",
           "|---|---|---|---|---|"]
    detail = ["", "| algorithm | group | runs | mean ratio (95% CI) | mean ratio_without_switch (95% CI) | difference (95% CI) |",
              "|---|---|---|---|---|---|"]
    for a, rs in by.items():
        sw = [r for r in rs if int(r["switched"]) == 1]
        rate = len(sw) / len(rs)
        top = [r for r in sw if r["trigger_top10"] == "1" or r["trigger_top10"] == 1]
        beat = [r for r in sw if r["trigger_could_beat_ihat"] in ("1", 1)]
        ts = f"{len(top) / len(sw):.3f}" if sw else "n/a"
        bs = f"{len(beat) / len(sw):.3f}" if sw else "n/a"
        out.append(f"| {a} | {len(rs)} | {rate:.3f} | {ts} | {bs} |")
        groups = [("no switch", [r for r in rs if int(r["switched"]) == 0]),
                  ("switch, trigger top-10%", top),
                  ("switch, trigger not top-10%", [r for r in sw if r not in top]),
                  ("switch, trigger could beat ihat", beat),
                  ("switch, trigger could not beat ihat", [r for r in sw if r not in beat])]
        for g, grs in groups:
            if not grs:
                continue
            x = [float(r["ratio"]) for r in grs]
            y = [float(r["ratio_without_switch"]) for r in grs]
            d = np.array(x) - np.array(y)
            fmt = lambda t: f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"
            detail.append(f"| {a} | {g} | {len(grs)} | {fmt(_ci(x))} | {fmt(_ci(y))} | {fmt(_ci(d))} |")
    note = ["", "ratio = E[value]/v* for the run; ratio_without_switch = v(ihat)/v*, the outcome had the "
            "algorithm stayed in prediction mode. Difference = ratio - ratio_without_switch. CIs are over runs "
            "(runs on the same instance are not independent across instances; treat as descriptive)."]
    return "\n".join(out + detail + note)


def stochastic_table(records: list) -> str:
    """records: dicts with algorithm, family, ratio_to_emax, lo, hi, n_samples, dist_source."""
    out = ["Stochastic benchmark: E[ALG]/E[max] (not a worst-case competitive ratio)", "",
           "| family | algorithm | E[ALG]/E[max] (95% CI) | samples | switch rate |", "|---|---|---|---|---|"]
    srcs = []
    for r in records:
        sr = r.get("switch_rate")
        out.append(f"| {r['family']} | {r['algorithm']} | {r['ratio_to_emax']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] "
                   f"| {r['n_samples']} | {'' if sr is None else f'{sr:.3f}'} |")
        if r["dist_source"] not in srcs:
            srcs.append(r["dist_source"])
    out += ["", "Distribution sources:"] + [f"- {s}" for s in srcs]
    return "\n".join(out)
