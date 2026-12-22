"""Task 4: Algorithm 1's guarantee as a function of m = |M|, the number of predictions with
error > theta (verifier case analysis, Karisani et al. Sections 3 and 4, with the m = 1
tightening of results/verifier/AUDIT.md; minimum over both readings of k). For m = 0 the
algorithm never switches and the ratio is at least (1 - eps)/(1 + eps).
VERIFIER numbers (numerical, finite grid m, k <= 20 plus large values), not proofs.
Output: results/task4/alg1_by_m.csv

    .venv/bin/python experiments/task4/alg1_by_m.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from secretary.verifier.cases import COSP, ROSP           # noqa: E402
from secretary.verifier.certify import enumerate_cases    # noqa: E402

rows = []
for model, P in (("ROSP", ROSP), ("COSP", COSP)):
    for kconv in ("excl", "lit"):
        for r in enumerate_cases(P, model, kconv=kconv, variant="tight_m1"):
            rows.append(dict(model=model, kconv=kconv, case=r.case, m=r.m, k=r.k, m2=r.m2, value=r.value))
df = pd.DataFrame(rows)
idx = df.groupby(["model", "m"]).value.idxmin()
out = df.loc[idx].sort_values(["model", "m"]).reset_index(drop=True)
out.to_csv(os.path.join(ROOT, "results", "task4", "alg1_by_m.csv"), index=False)
print(out.to_string())
