"""Profile the sports dataset: python experiments/datasets_v2/run_sports.py [seed]. Writes results/datasets/sports/
(meta.json, predictors.csv, shape.csv from the shared profiler, plus weekly_n.csv and league_summary.csv)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, profile  # noqa: E402

from secretary import datasets as D  # noqa: E402


def extra_summaries(seed: int) -> None:
    tb = D.load("sports", seed=seed)
    out = os.path.join(ROOT, "results", "datasets", "sports")
    df = tb.df
    wk = df.groupby("batch_id").agg(batch_start=("batch_start", "first"), split=("split", "first"),
                                    n=("value", "size"), max_value=("raw_value", "max"),
                                    leagues=("league", "nunique"))
    wk.reset_index().to_csv(os.path.join(out, "weekly_n.csv"), index=False)
    test = df[df.split == "test"]
    rows = []
    for lg, g in test.groupby("league"):
        r = {"league": lg, "test_matches": len(g), "mean_value": g.raw_value.mean(),
             "share_of_weekly_best": float(
                 (test.loc[test.groupby("batch_id").value.idxmax(), "league"] == lg).mean())}
        for p in tb.predictors:
            r[f"median_rel_err_{p}"] = float((1 - g[f"pred_{p}"] / g.value).abs().median())
        rows.append(r)
    import pandas as pd
    pd.DataFrame(rows).round(4).to_csv(os.path.join(out, "league_summary.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    profile("sports", seed=seed)
    extra_summaries(seed)
