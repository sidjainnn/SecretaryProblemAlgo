"""Switch log in the shared schema (CLAUDE.md, "Switch log schema"). One row per run of an
algorithm that can switch modes. Synthetic rows go to results/switch_log/sim_*.csv, real-data
rows to results/switch_log/real_*.csv, so both can be compared directly.

Definitions used here:
- switched: the algorithm actually entered secretary mode during the run (before any hire).
- trigger_rank: 1 = most valuable candidate in the instance or batch.
- trigger_top10: trigger_rank <= ceil(n / 10).
- trigger_could_beat_ihat: trigger_value > vhat(ihat) / (1 + theta), as in the schema.
- hired_idx: most probable hire (empty if the algorithm hires nobody with positive
  probability); hired_value and ratio are expected values over the algorithm's coins.
- ratio_without_switch: v(ihat) / v*, the outcome if the algorithm had stayed in prediction
  mode (it hires ihat when ihat arrives).
"""
from __future__ import annotations

import csv
import json
import math
import os
from typing import Iterable

import numpy as np

from .core import Algorithm, Instance, run, sample_times

SCHEMA = [
    "run_id", "algorithm", "params", "dataset_or_generator", "batch_id", "n", "eps", "seed",
    "switched", "t_switch", "ihat_arrived_before_switch",
    "trigger_idx", "trigger_value", "trigger_pred", "trigger_rank", "trigger_top10",
    "trigger_error", "trigger_could_beat_ihat",
    "hired_idx", "hired_value", "ratio", "ratio_without_switch",
]


def row_for_run(alg: Algorithm, inst: Instance, times: np.ndarray, *, run_id: str,
                dataset_or_generator: str, batch_id, seed) -> dict:
    if not alg.can_switch:
        raise ValueError(f"{alg.name} cannot switch modes; it has no switch-log rows")
    res = run(alg, inst, times)
    n, ihat, vstar = inst.n, inst.i_hat, inst.v_star
    rank = np.empty(n, dtype=int)
    rank[np.argsort(-inst.v)] = np.arange(1, n + 1)
    row = {
        "run_id": run_id, "algorithm": alg.name, "params": json.dumps(alg.params(), sort_keys=True),
        "dataset_or_generator": dataset_or_generator, "batch_id": batch_id, "n": n,
        "eps": inst.eps, "seed": seed, "switched": int(res.switched),
        "t_switch": "", "ihat_arrived_before_switch": "", "trigger_idx": "", "trigger_value": "",
        "trigger_pred": "", "trigger_rank": "", "trigger_top10": "", "trigger_error": "",
        "trigger_could_beat_ihat": "",
    }
    if res.switched:
        j = int(res.trigger_idx)
        row.update({
            "t_switch": res.t_switch,
            "ihat_arrived_before_switch": int(times[ihat] < res.t_switch),
            "trigger_idx": j, "trigger_value": inst.v[j], "trigger_pred": inst.vhat[j],
            "trigger_rank": int(rank[j]), "trigger_top10": int(rank[j] <= math.ceil(n / 10)),
            "trigger_error": abs(1.0 - inst.vhat[j] / inst.v[j]),
            "trigger_could_beat_ihat": int(inst.v[j] > inst.vhat[ihat] / (1.0 + alg.theta)),
        })
    hp = res.hire_probs
    row.update({
        "hired_idx": int(np.argmax(hp)) if hp.max() > 0 else "",
        "hired_value": res.expected_value,
        "ratio": res.expected_value / vstar,
        "ratio_without_switch": inst.v[ihat] / vstar,
    })
    return row


def rows_for_instance(alg: Algorithm, inst: Instance, n_runs: int, seed: int, *,
                      prefix: str, generator: str, batch_id) -> list:
    rng = np.random.default_rng(seed)
    return [row_for_run(alg, inst, sample_times(alg, inst, rng),
                        run_id=f"{prefix}:{alg.name}:{batch_id}:{s}",
                        dataset_or_generator=generator, batch_id=batch_id, seed=seed)
            for s in range(n_runs)]


def write_csv(rows: Iterable[dict], path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in SCHEMA})
    return path
