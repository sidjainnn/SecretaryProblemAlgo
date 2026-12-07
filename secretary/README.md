# secretary: simulator for the secretary problem with predictions

Setup (from the repo root):

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
```

lightgbm (used only by the real-data pipeline) needs OpenMP on macOS: `brew install libomp`.

Layout:

- `core.py`: `Instance`, `Algorithm` interface, arrival-time sampling.
- `algorithms/`: Dynkin, blind trust, Fujii-Yoshida (original and Section 6.1 refined), Karisani et al. Algorithm 1 (COSP and ROSP presets), prophet (single threshold).
- `evaluate.py`: Monte Carlo with 95% CIs, exact evaluator for n <= 7, stochastic benchmark E[ALG]/E[max].
- `generators.py`: instance families with an explicit prediction-error level.
- `switchlog.py`: switch-log rows in the shared schema.
- `viz/`: single-instance timeline animation and summary tables.

Experiments live in `experiments/sim_*.py` and write to `results/sim/` and `results/switch_log/sim_*.csv`.
