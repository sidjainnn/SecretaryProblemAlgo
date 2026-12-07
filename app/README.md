# Web app

An interactive front end for the `secretary` simulator, built with Streamlit. It imports the
package directly, so every number matches the tests and experiments.

## Run locally

From the repo root:

```
.venv/bin/pip install -r app/requirements.txt
.venv/bin/streamlit run app/app.py
```

Then open http://localhost:8501.

## Tabs

- **One instance**: pick an algorithm and an instance (generated or typed in), step through the
  arrivals or press Play, and see the switch moment, hire probabilities and score. The published
  Algorithm 1 parameters can be changed; the stated guarantee is shown only for the published ones.
- **Many instances**: score vs eps over generated families, with the stated bounds drawn on the
  plot. The curve is the lowest score found, not the competitive ratio.
- **Switch analysis**: the neutral switch report in the shared schema, downloadable as CSV.
- **Stochastic benchmark (prophet)**: E[ALG]/E[max] on per-candidate LogNormal distributions,
  kept separate from the worst-case tabs.
- **Real data**: precomputed results from `results/real_data/` (nothing is recomputed).

Scores are exact for n <= 6 and Monte Carlo with 95% CIs above that.

## Deploying (not done yet; check with the mentors before making it public)

- Hugging Face Spaces or Streamlit Community Cloud: point the app at `app/app.py` and
  `app/requirements.txt`. Both can be kept private.
- Static hosting with no server: stlite (Streamlit in the browser via Pyodide) can serve the same
  file from GitHub Pages; numpy, scipy, matplotlib and pandas all run in Pyodide.

The app shows only the published algorithms and parameters.
