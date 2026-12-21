"""Redraw the Task 3 figures from the saved CSVs (no recomputation).

    .venv/bin/python experiments/task3/fig_task3.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_task3 import OUT, figures  # noqa: E402

figures(pd.read_csv(os.path.join(OUT, "batch_features.csv")), pd.read_csv(os.path.join(OUT, "synthetic.csv")),
        pd.read_csv(os.path.join(OUT, "by_n.csv")))
