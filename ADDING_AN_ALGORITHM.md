# Adding an algorithm

1. **Write one plug-in file** in `secretary/algorithms/`, subclassing `secretary.core.Algorithm`:
   - `reset(vhat, dists=None)`: called once per run with every prediction (and the
     per-candidate distributions, if the instance has them).
   - `step(i, t, v)`: candidate `i` arrives at time `t` with value `v`. Return the probability
     of hiring it, given that nobody has been hired yet. After a "no hire" the plug-in's state
     must not depend on its own coin flips; the evaluator then computes coins exactly.
   - `breakpoints()`: every time in (0, 1) the rule compares arrival times against (for
     example `[tau]`). The exact evaluator relies on this list being complete.
   - Optional:
     - `fixed_times(vhat)`: COSP, i.e. candidates whose arrival times the algorithm sets.
     - `params()`: a dict of the plug-in's parameters, used in reports.
     - `can_switch` and `switch_info()`: for the switch log.
     - `consistent = True`: if the source claims ratio 1 at eps = 0.
     - `claimed_bound(inst)`: the stated worst-case guarantee.
     - `stochastic_guarantee`: the claimed E[ALG]/E[max] for distribution-based rules.
2. **Register it** (one line) in `secretary/algorithms/__init__.py`. If it has a published
   worst-case bound, add the bound and its source to `secretary/bounds.py`, or define
   `claimed_bound` on the plug-in.
3. **Run every gate** on it:

   ```
   .venv/bin/python -m secretary.check "secretary.algorithms:MyRule" --kwargs '{"tau": 0.3}'
   ```

   G1 to G4 are the validation gates, WC is the worst-case search, and ST is the stochastic
   guarantee check (details in `secretary/check.py`). A FAIL means a bug until shown otherwise.
   Never loosen a gate to make it pass.
4. Only after the gates pass, use it in experiments (real data, switch log, verifier).
