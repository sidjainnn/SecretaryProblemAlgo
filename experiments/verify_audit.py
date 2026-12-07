"""Audit of the Karisani et al. case analysis (gate 6). Writes results/verifier/audit_table.csv
(minimum per case under every reading) and results/verifier/audit_meta.json.
The interpretation is in results/verifier/AUDIT.md (written by hand from these numbers)."""
import json, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import pandas as pd
from secretary.verifier.cases import COSP, ROSP
from secretary.verifier.certify import certify, LARGE

OUT = os.path.join(ROOT, "results", "verifier")
os.makedirs(OUT, exist_ok=True)
READINGS = [  # (k convention, m2 grid, Case 6.1 term, formula variant)
    ("lit", "paper", 0.0, "paper"),
    ("lit", "admissible", "theta", "paper"),
    ("excl", "admissible", "theta", "paper"),
    ("excl", "admissible", 0.0, "paper"),
    ("excl", "admissible", "theta", "tight_m1"),
    ("lit", "admissible", "theta", "tight_m1"),
]
rows = []
t0 = time.time()
for model, P in (("COSP", COSP), ("ROSP", ROSP)):
    for kconv, grid, r, var in READINGS:
        worst, per, allrows = certify(P, model, kconv=kconv, grid=grid, r=r, variant=var)
        for c, x in per.items():
            rows.append({"model": model, "kconv": kconv, "m2_grid": grid, "case6_r": r, "variant": var,
                         "case": c, "min_value": x.value, "argmin_m": x.m, "argmin_k": x.k, "argmin_m2": x.m2,
                         "is_overall_min": x is worst, "n_triples": sum(1 for y in allrows if y.case == c)})
        print(model, kconv, grid, r, var, f"{worst.value:.4f}", worst, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "audit_table.csv"), index=False)
json.dump({"params": {"COSP": COSP, "ROSP": ROSP}, "T_small": 20, "large_values": LARGE,
           "runtime_s": time.time() - t0}, open(os.path.join(OUT, "audit_meta.json"), "w"), indent=2)
