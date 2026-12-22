"""Profile the electricity dataset: python experiments/datasets_v2/run_electricity.py [seed].

Writes results/datasets/electricity/ through common.profile (main table: zone-days with all
prices > 0), plus two small extra summaries:
  predictors_floor.csv  the same predictor table for the floor=1.0 variant (all 24-hour days)
  batches_by_zone.csv   history / test batch counts per zone and the dropped / floored counts
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, predictor_table, profile  # noqa: E402

from secretary import datasets as D  # noqa: E402

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    profile("electricity", seed=seed)
    out = os.path.join(ROOT, "results", "datasets", "electricity")

    main = D.load("electricity", seed=seed)
    fl = D.load("electricity", seed=seed, floor=1.0)
    D.validate(fl)
    pf = predictor_table(fl)
    pf.to_csv(os.path.join(out, "predictors_floor.csv"), index=False)
    print("floor=1.0 variant:\n" + pf.round(3).to_string(index=False))

    def counts(tb, label):
        b = tb.df.groupby("batch_id").agg(zone=("zone", "first"), split=("split", "first"),
                                          floored=("floored", "any"), tie=("tie_jitter", "first"))
        g = b.groupby(["zone", "split"]).agg(batches=("floored", "size"), floored=("floored", "sum"),
                                             tied=("tie", "sum")).reset_index()
        g.insert(0, "variant", label)
        return g
    import pandas as pd
    bz = pd.concat([counts(main, "main"), counts(fl, "floor=1.0")], ignore_index=True)
    bz.to_csv(os.path.join(out, "batches_by_zone.csv"), index=False)
    print(bz.to_string(index=False))
    with open(os.path.join(out, "value_changes_floor.json"), "w") as f:
        json.dump(fl.meta["value_changes"], f, indent=2)
