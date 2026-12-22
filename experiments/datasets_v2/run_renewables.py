"""Profile the renewables dataset, wind and solar: python experiments/datasets_v2/run_renewables.py [seed].

Wind (registered name "renewables") goes through common.profile and writes results/datasets/renewables/.
Solar (registered name "renewables_solar") uses the same tables from common, written to
results/datasets/renewables/solar/ so that every output of this dataset stays in one folder.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, D, _git_commit, predictor_table, profile, shape_table  # noqa: E402


def profile_to(name: str, out: str, seed: int = 0) -> dict:
    """Same outputs as common.profile, written to a chosen folder."""
    t0 = time.time()
    tb = D.load(name, seed=seed)
    rep = D.validate(tb)
    os.makedirs(out, exist_ok=True)
    pt, st = predictor_table(tb), shape_table(tb)
    pt.to_csv(os.path.join(out, "predictors.csv"), index=False)
    st.to_csv(os.path.join(out, "shape.csv"), index=False)
    meta = dict(tb.meta)
    meta.update({"validation": rep, "seed": seed, "config": {}, "runtime_s": round(time.time() - t0, 1),
                 "git_commit": _git_commit(),
                 "shape_summary": st.drop(columns="batch_id").median(numeric_only=True).round(4).to_dict()})
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(json.dumps(rep, indent=1, default=str))
    print(pt.round(3).to_string(index=False))
    print("median batch shape:", meta["shape_summary"])
    return meta


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print("=== wind")
    profile("renewables", seed=seed)
    print("=== solar")
    profile_to("renewables_solar", os.path.join(ROOT, "results", "datasets", "renewables", "solar"), seed=seed)
