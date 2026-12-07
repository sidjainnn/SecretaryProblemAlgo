"""Switch analysis on synthetic data (mentor items 3 and 4), in the shared switch-log schema.

Every switch-capable plug-in (FY, FY refined, Karisani ROSP and COSP) runs on every generator
family at several error levels, n = 50 (so 'top 10%' = the top 5 candidates). One switch-log
row per run goes to results/switch_log/sim_switch_analysis_<seed>.csv. The neutral summary
(switch rate, top-10% vs other triggers, could-beat-ihat share, ratio vs ratio_without_switch
per group) goes to results/sim/switch_report.md, overall and per generator.
"""
import os
import time
from collections import defaultdict

import numpy as np

from _common import SIM, SWITCH, write_meta
from secretary import generators as g
from secretary.algorithms import FujiiYoshida, FujiiYoshidaRefined, Karisani
from secretary.switchlog import rows_for_instance, write_csv
from secretary.viz.summary import switch_report

SEED = 11
N = 50
INSTANCES = 20
RUNS = 10
ERRS = [0.3, 0.7, 0.9, 1.5]
NEEDS_ERR_BELOW_1 = {"hard_underpredicted_best", "fy_adversarial"}

algs = [FujiiYoshida(), FujiiYoshidaRefined(), Karisani.rosp(), Karisani.cosp()]
rng = np.random.default_rng(SEED)
rows = []
t0 = time.time()
for name, f in g.DETERMINISTIC.items():
    for e in ERRS:
        if e >= 1 and name in NEEDS_ERR_BELOW_1:
            continue
        for b in range(INSTANCES):
            inst = f(N, e, rng)
            for alg in algs:
                rows += rows_for_instance(alg, inst, RUNS, seed=int(rng.integers(2**31)), prefix="sim",
                                          generator=f"{name}(err={e})", batch_id=f"{name}-{e}-{b}")
path = write_csv(rows, os.path.join(SWITCH, f"sim_switch_analysis_{SEED}.csv"))

parts = [f"# Switch analysis, synthetic instances (seed {SEED})", "",
         f"n = {N}, {INSTANCES} instances per (generator, error level), {RUNS} arrival sequences per "
         f"instance per algorithm. Error levels {ERRS}. Rows: {len(rows)} in `{os.path.relpath(path, os.path.dirname(SIM))}`.",
         "Numbers are descriptive Monte Carlo statistics; they are not worst-case bounds.", "",
         "## All generators pooled", "", switch_report(rows)]
by_gen = defaultdict(list)
for r in rows:
    by_gen[r["dataset_or_generator"].split("(")[0]].append(r)
for gname, grs in by_gen.items():
    parts += ["", f"## {gname}", "", switch_report(grs)]
by_cfg = defaultdict(list)
for r in rows:
    by_cfg[(r["dataset_or_generator"], r["algorithm"])].append(r)
parts += ["", "## Mean ratio by generator, error level and algorithm", "",
          "| generator (error level) | algorithm | runs | switch rate | mean ratio | mean ratio_without_switch |",
          "|---|---|---|---|---|---|"]
for (gn, a), rs in sorted(by_cfg.items()):
    parts.append(f"| {gn} | {a} | {len(rs)} | {np.mean([r['switched'] for r in rs]):.3f} | "
                 f"{np.mean([r['ratio'] for r in rs]):.4f} | {np.mean([r['ratio_without_switch'] for r in rs]):.4f} |")
with open(os.path.join(SIM, "switch_report.md"), "w") as fh:
    fh.write("\n".join(parts) + "\n")
write_meta("switch_analysis", seed=SEED, n=N, instances=INSTANCES, runs=RUNS, errs=ERRS,
           algorithms={a.name: a.params() for a in algs}, rows=len(rows), runtime_s=time.time() - t0)
print(f"{len(rows)} rows in {time.time() - t0:.0f}s")
