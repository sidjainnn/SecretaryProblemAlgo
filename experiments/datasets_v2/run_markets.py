"""Profile the markets dataset: python experiments/datasets_v2/run_markets.py [seed]. Writes results/datasets/markets/."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import profile  # noqa: E402

if __name__ == "__main__":
    profile("markets", seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
