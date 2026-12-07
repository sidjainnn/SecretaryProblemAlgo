"""Redraw results/task1/fig_cutoff_sweep.png from the saved sweep (run_ablation.py writes the CSVs):
    .venv/bin/python experiments/task1/fig_cutoff_sweep.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_ablation import OUT, fig  # noqa: E402

fig(pd.read_csv(os.path.join(OUT, "cutoff_sweep.csv")),
    pd.read_csv(os.path.join(OUT, "cutoff_best.csv")).to_dict("records"))
