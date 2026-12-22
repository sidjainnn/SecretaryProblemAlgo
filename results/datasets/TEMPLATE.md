# Dataset card: <name>

Fill every section. Numbers come from `results/datasets/<name>/meta.json`, `predictors.csv`
and `shape.csv` (written by `python experiments/datasets_v2/run_<name>.py`). No em dashes.

## Source and license
- Where the raw data comes from (URL), who publishes it, the license or terms of use.
- Download date and SHA-256 of every raw file (also in meta.json).

## One instance (one hire)
- What one batch is (one day, one round, one hour...), the decision it stands for, and n.
- Arrival time t: real time scaled to [0, 1], or random. Say which, and why.
- History / test split: the dates, and why history is strictly earlier.
- Batches dropped and why (missing data, too few candidates...), with counts.

## Value
- Exact definition and unit. Why it is positive.
- Every change made to values (floors, caps, filters, tie-breaking noise), with the share of
  rows and batches affected.

## Predictors (weak to strong)
For each: what it is, kind (external / fitted / rule), what data it uses, when it is known
relative to the decision, and for fitted ones the training window (must end before test).
Table from predictors.csv: median relative error, share of rows with error > 0.63, share of
batches where the top prediction is the true best, blind-trust ratio.

## Value shape
Median over test batches: n, second best / best, number within 90% and 95% of the best,
mean / max, Dynkin's exact expected ratio. One sentence on what kind of instance this is
(standout best, many near-best, heavy tail, ties).

## Caveats
Anything that could make results on this dataset misleading.

## Reproduce
The single command, the seed, and the expected runtime.
