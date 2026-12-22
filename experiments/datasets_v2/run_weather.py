"""Profile the weather dataset: python experiments/datasets_v2/run_weather.py [seed].
Writes results/datasets/weather/ (meta.json, predictors.csv, shape.csv) for the default Kelvin
table, plus small extras: predictors_by_city.csv, forecast_error_by_lead.csv and
predictors_sunshine.csv (config value="sunshine")."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, predictor_table, profile, shape_table  # noqa: E402

from secretary import datasets as D  # noqa: E402
from secretary.datasets import weather as W  # noqa: E402

OUT = os.path.join(ROOT, "results", "datasets", "weather")


def extras(seed):
    tb = D.load("weather", seed=seed)
    test = tb.df[tb.df.split == "test"]
    rows = []
    for city, g in test.groupby("city", sort=False):
        sub = D.DatasetTable(g, tb.meta)
        pt = predictor_table(sub)
        pt.insert(0, "city", city)
        pt["value_std_K_within_batch_median"] = float(g.groupby("batch_id").value.std().median())
        rows.append(pt)
    pd.concat(rows).to_csv(os.path.join(OUT, "predictors_by_city.csv"), index=False)

    # forecast error by lead on test days, in deg C (absolute error, all cities)
    daily, _ = W.daily_table()
    first_test = pd.Timestamp(tb.meta["split"]["first_test_start"])
    d = daily[daily.date >= first_test]
    er = [{"lead_days": L, "median_abs_err_C": float((d[f"fc_tmax_c_lead{L}"] - d.tmax_c).abs().median()),
           "mean_err_C": float((d[f"fc_tmax_c_lead{L}"] - d.tmax_c).mean()),
           "coverage": float(d[f"fc_tmax_c_lead{L}"].notna().mean())} for L in range(1, W.MAX_LEAD + 1)]
    pd.DataFrame(er).to_csv(os.path.join(OUT, "forecast_error_by_lead.csv"), index=False)

    sun = D.load("weather", seed=seed, value="sunshine")
    rep = D.validate(sun)
    ps = predictor_table(sun)
    ps.to_csv(os.path.join(OUT, "predictors_sunshine.csv"), index=False)
    with open(os.path.join(OUT, "sunshine_summary.json"), "w") as f:
        json.dump({"validation": rep, "value_changes": sun.meta["value_changes"],
                   "shape_summary": shape_table(sun).drop(columns="batch_id").median().round(4).to_dict()},
                  f, indent=2, default=str)
    print("sunshine:", json.dumps(rep, default=str))
    print(ps.round(3).to_string(index=False))


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    profile("weather", seed=seed)
    extras(seed)
