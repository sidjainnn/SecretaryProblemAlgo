"""Manifold prediction markets (Meeting 4 batches): pick one market from a batch of 100.

Source: test_predictions.csv of github.com/cherry8177/manifold_prediction (third-party model of
each market's popularity score, 0 to 100). Batches: within each creation cohort (quarter), markets
shuffled with the seed and cut into groups of 100; arrival times uniform (random order). History:
cohorts 2025-Q2 and 2025-Q3; test: 2025-Q4 and 2026-Q1. Values and predictions get the Meeting 4
1e-6 tie-breaking jitter. This is exactly secretary.realdata.load_all(seed)['manifold'].
"""
from __future__ import annotations

import pandas as pd

from .. import realdata as R
from . import DatasetTable, register
from ._meeting4 import load_all, source


def _quarter_start(cohort: str) -> str:
    y, q = cohort.split("-Q")
    return pd.Timestamp(year=int(y), month=3 * (int(q) - 1) + 1, day=1).isoformat()


@register("markets")
def load(seed: int = 0, **config) -> DatasetTable:
    b = load_all(seed)["manifold"]
    df = pd.DataFrame({
        "batch_id": b.batch.values,
        "batch_start": b.cohort.map(_quarter_start).values,
        "t": b.t.values,
        "value": b.actual.values,
        "split": b.is_train.map({True: "history", False: "test"}).values,
        "pred_weak": b.pred_weak.values,
        "pred_provided": b.pred_provided.values,
        "market_id": b.market_id.values,
        "market_family": b.market_family.values,
        "cohort": b.cohort.values,
    })
    hist_end = df[df.split == "history"].batch_start.max()
    meta = {
        "name": "markets",
        "description": "Manifold markets, batches of 100 within a creation quarter (Meeting 4).",
        "value_definition": "popularity score 0 to 100 (third-party percentile; capped at 100), plus 1e-6 jitter",
        "order": "random",
        "sources": [source(R.MANIFOLD_ZIP, R._path("manifold.zip"))],
        "predictors": {
            "weak": {"description": "mean history popularity of the market's family", "kind": "rule",
                     "trained_on": "history", "train_end": hist_end},
            "provided": {"description": "the repository's regression model (its out-of-time test predictions)",
                         "kind": "external"},
        },
        "seed": seed,
        "notes": "Arrival times are uniform random (not real time). Task 0 audit: results/notes/audit.md.",
    }
    return DatasetTable(df, meta)
