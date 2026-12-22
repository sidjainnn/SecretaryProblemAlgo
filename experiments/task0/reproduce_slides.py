"""Task 0, step 2: rerun the ORIGINAL Meeting 4 logic (secretary_batches.py, imported read-only,
not modified) with different seeds of its global rng, and record the slide metrics per seed.

The original script runs load_pm, run(pm), load_llm, run(llm) with one global
rng = np.random.default_rng(0). Here the module is imported and its global rng is replaced
by default_rng(seed) before that same sequence. The only other change is that the Manifold
zip is served from the local cache (data/manifold.zip) instead of being downloaded each time;
its bytes are identical (SHA-256 recorded in the meta file).

Usage: python experiments/task0/reproduce_slides.py 0 20     (seeds 0..20 inclusive)
Output: results/task0/slides_by_seed.csv (one row per seed, dataset, algorithm), appended
seed by seed so a long run can be resumed.
"""
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)                                  # the script uses DATA_DIR = "data" (relative)
import secretary_batches as sb                  # noqa: E402

ZIP = os.path.join(ROOT, "data", "manifold.zip")
OUT = os.path.join(ROOT, "results", "task0", "slides_by_seed.csv")


class _Cached:
    def __init__(self, b):
        self.b = b

    def read(self):
        return self.b


_zip = open(ZIP, "rb").read()
sb.urllib.request.urlopen = lambda url: _Cached(_zip)

ALGS = {"dynkin": ("dynkin", "dynkin_best"), "prophet": ("prophet", "prophet_best"),
        "blind": ("blind", "blind_best"), "alg1": ("musco", "musco_pbest")}


def metrics(res, dataset, seed, T):
    rows = []
    for a, (vc, bc) in ALGS.items():
        rows.append({"seed": seed, "dataset": dataset, "algorithm": a, "batches": len(res),
                     "ratio_of_sums": res[vc].sum() / res.best_actual.sum(),
                     "mean_batch_ratio": (res[vc] / res.best_actual).mean(),
                     "p_best": res[bc].mean(),
                     "zero_hire_share": float((res[vc] == 0).mean()),
                     "alg1_switch_rate": res.musco_switched.mean() if a == "alg1" else np.nan,
                     "prophet_T": T})
    return rows


def main(lo, hi):
    done = set()
    if os.path.exists(OUT):
        done = set(pd.read_csv(OUT).seed.unique())
    for seed in range(lo, hi + 1):
        if seed in done:
            continue
        t0 = time.time()
        sb.rng = np.random.default_rng(seed)
        pm = sb.load_pm()
        res_pm, T_pm, _ = sb.run(pm)
        llm = sb.load_llm()
        res_llm, T_llm, _ = sb.run(llm)
        rows = metrics(res_pm, "markets", seed, T_pm) + metrics(res_llm, "llm", seed, T_llm)
        df = pd.DataFrame(rows)
        df.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    meta = {"script": "secretary_batches.py (unmodified, imported)",
            "script_sha256": hashlib.sha256(open(os.path.join(ROOT, "secretary_batches.py"), "rb").read()).hexdigest(),
            "manifold_zip_sha256": hashlib.sha256(_zip).hexdigest(),
            "azure_csv_size": os.path.getsize(os.path.join(ROOT, "data", "azure_conv_1week.csv")),
            "seeds": [lo, hi]}
    json.dump(meta, open(os.path.join(ROOT, "results", "task0", "slides_by_seed_meta.json"), "w"), indent=2)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
