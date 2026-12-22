"""Azure LLM inference trace (Meeting 4 batches): pick one request per hour, n = 500.

Source: AzureLLMInferenceTrace_conv_1week.csv (Azure Public Dataset). 1% of requests sampled with
the seed, 500 per hour, arrival time = real time within the hour (chronological order). History:
the first 2 days; test: the remaining 5. Value: generated (output) tokens, plus 1e-6 jitter.
This is exactly secretary.realdata.load_all(seed)['llm'].
"""
from __future__ import annotations

import pandas as pd

from .. import realdata as R
from . import DatasetTable, register
from ._meeting4 import load_all, source


@register("llm")
def load(seed: int = 0, **config) -> DatasetTable:
    d = load_all(seed)
    b, raw = d["llm"], d["llm_raw"]
    start = pd.to_datetime(b.batch)
    df = pd.DataFrame({
        "batch_id": b.batch.values,
        "batch_start": start.dt.strftime("%Y-%m-%dT%H:%M:%S").values,
        "t": b.t.values,
        "value": b.actual.values,
        "split": b.is_train.map({True: "history", False: "test"}).values,
        **{c: b[c].values for c in b.columns if c.startswith("pred_")},
        "ContextTokens": b.ContextTokens.values,
    })
    train_end = (raw.ts.min().floor("D") + pd.Timedelta(days=R.LLM_TRAIN_DAYS)).tz_localize(None).isoformat()
    meta = {
        "name": "llm",
        "description": "Azure LLM conversation trace, one week; 500 sampled requests per hour (Meeting 4).",
        "value_definition": "generated tokens of the request, plus 1e-6 jitter (ties at the 1,024-token cap remain near-ties)",
        "order": "chronological",
        "sources": [source(R.AZURE_URL, R._path("azure_conv_1week.csv"))],
        "predictors": {
            "weak": {"description": "history median of generated tokens by hour of day", "kind": "rule",
                     "trained_on": "history", "train_end": train_end},
            "lgbm": {"description": "Meeting 4 LightGBM on log context tokens, hour of day, day of week",
                     "kind": "fitted", "trained_on": "history", "train_end": train_end},
            "lgbm_lag": {"description": "LightGBM plus lagged arrival-time features (>= 5 minutes old)",
                         "kind": "fitted", "trained_on": "history", "train_end": train_end},
        },
        "predictor_metrics": d["llm_metrics"],
        "seed": seed,
    }
    return DatasetTable(df, meta)
