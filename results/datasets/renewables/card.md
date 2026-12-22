# Dataset card: renewables (wind and solar)

Two variants of one dataset module (`secretary/datasets/renewables.py`):
- wind: registered name `renewables` (default `kind="wind"`); results in this folder.
- solar: registered name `renewables_solar` (same as `renewables` with `kind="solar"`); results in `solar/`.

## Source and license
- Elia Open Data (Elia Transmission Belgium, the Belgian TSO), opendata.elia.be, Opendatasoft
  export API (no key), under the Elia Open Data Licence (attribution: Elia Transmission Belgium SA).
  - wind: dataset `ods031`, "Wind power production estimation and forecast on Belgian grid (Historical)".
  - solar: dataset `ods032`, "Photovoltaic power production estimation and forecast on Belgian grid (Historical)".
- Six CSV exports (one per dataset and local calendar year 2022, 2023, 2024), downloaded
  sequentially on 2026-12-22 to `data/raw/renewables/` (not in git). Exact URLs and SHA-256 are in
  `meta.json` and `solar/meta.json` (`sources`); first characters of each hash:
  wind 2022 `d164cd13`, 2023 `cd1e8a5e`, 2024 `b4447c8c`; solar 2022 `246765b5`, 2023 `c36f7e04`, 2024 `407154ef`.

## One instance (one hire)
- One batch = one local calendar day (Europe/Brussels). The decision: commit (sell) the day's
  output once, at the best quarter-hour.
  - wind: candidates are all 96 quarter-hours, n = 96.
  - solar: candidates are the daylight quarter-hours only (measured > 0 and day-ahead forecast > 0),
    so n follows the season: min 31, median 49, max 68 (over all batches).
- Arrival time t = (local quarter index + 0.5) / 96, real clock time, so order is chronological
  (not ROSP). For solar t only covers daylight (about 0.2 to 0.92).
- batch_id `wind-YYYY-MM-DD` or `solar-YYYY-MM-DD`; batch_start is the ISO date.
- Split: history = 2022-01-01 to 2023-12-31, test = 2024-01-01 to 2024-12-31. Whole days, so
  every history batch ends before the first test batch starts.

| variant | history batches | test batches | n |
|---|---|---|---|
| wind | 717 | 364 | 96 every batch |
| solar | 726 | 364 | 31 / 49 / 68 (min / median / max) |

- Batches dropped (of 1,096 local days):
  - 6 DST change days (92 or 100 quarters), both variants: 2022-03-27, 2022-10-30, 2023-03-26,
    2023-10-29, 2024-03-31, 2024-10-27.
  - No other day was incomplete.
  - wind: 9 days (0.83% of the 1,090 days with 96 quarters, all in 2023, so all history) have at
    least one quarter-hour with Belgium total measured <= 0 (between 1 and 18 quarter-hours at
    exactly 0 MW; these look like data gaps). Whole days are dropped.
  - solar: no further days dropped (every day has at least 31 daylight quarters).

## Value
- wind: Belgium total wind output, the sum of Elia's 5 segments (offshore Federal; onshore
  Flanders and Wallonia, each Elia-connected and DSO-connected), field `measured` ("Measured &
  Upscaled"), MW, quarter-hour average. A quarter-hour is NaN unless all 5 segments are present
  (none was missing). Positive because days with any value <= 0 are dropped.
- solar: Belgium total photovoltaic output (region `Belgium`, already the national total),
  field `measured`, MW, quarter-hour average. Positive by the daylight filter.
- Changes to values: only tie-breaking. Elia values have 2 decimals, so ties happen: 58 of 1,081
  wind batches (5.4%) and 1 of 1,090 solar batches (0.09%) had tied values. Those batches (and only
  those) get `break_ties` with `default_rng(seed)`, relative noise below 1e-6. The raw value is kept
  in the column `measured_mw`. No near-tied maximum remains (validation report).

## Predictors (weak to strong)
All known at the start of the day (the decision) except `intraday`.

- `persist` (rule): measured at the same local quarter-hour yesterday. NaN if yesterday is not a
  96-quarter day or the value is <= 0. Known at decision time.
- `weekahead` (external): Elia week-ahead forecast (`weekaheadforecast`). The portal gives no exact
  issue time; it is the forecast with the longest horizon (days ahead), so it predates the day-ahead.
- `dayahead` (external): Elia day-ahead forecast published at 6 PM (Brussels) the day before
  (`dayaheadforecast`, labelled "Day-ahead 6PM forecast" on the portal). The 11 AM day-ahead
  (`dayahead11hforecast`) is kept as metadata column `dayahead11h_mw`, not used as a predictor.
  Its 10% and 90% quantiles are optional columns `q10_dayahead`, `q90_dayahead`.
- `lgbm` (fitted): LightGBM regressor of measured on dayahead, weekahead, persist, quarter index
  and month, fitted on HISTORY candidate rows only (2022 and 2023; train_end 2024-01-01, which is
  the end of the last history day and equals the first test batch_start). Fixed parameters in
  `meta.json`, deterministic.
- `intraday` (external): Elia most-recent forecast (`mostrecentforecast`). Top rung of the quality
  ladder only: not available at decision time for later quarters (Elia updates it during the day).
  Marked `known_at_decision: false` in meta.

The data has no issue timestamps, so issue times above are Elia's definitions and cannot be
tested; the tests check the labels and that `persist` uses only yesterday's measured values.

Predictions <= 0 become NaN. Share of rows NaN (missing in source + set NaN because <= 0):

| predictor | wind | solar |
|---|---|---|
| persist | 0.65% + 0.07% | 0.57% + 0.24% |
| weekahead | 1.85% + 0% | 0.22% + 0.002% |
| dayahead | 0% | 0% |
| lgbm | 0% + 0.14% | 0% + 0.04% |
| intraday | 0% | 0% |

Test rows, from `predictors.csv` (wind) and `solar/predictors.csv`:

| variant | predictor | kind | median rel. error | rows err > 0.63 | batches with max err > 0.63 | top pred is best | blind trust |
|---|---|---|---|---|---|---|---|
| wind | persist | rule | 0.73 | 56% | 94% | 3.3% | 0.60 |
| wind | weekahead | external | 0.68 | 52% | 92% | 4.3% | 0.63 |
| wind | lgbm | fitted | 0.20 | 13% | 57% | 15.4% | 0.91 |
| wind | dayahead | external | 0.17 | 14% | 60% | 19.0% | 0.92 |
| wind | intraday | external | 0.12 | 9.5% | 54% | 21.7% | 0.93 |
| solar | persist | rule | 0.45 | 37% | 98% | 6.6% | 0.87 |
| solar | weekahead | external | 0.38 | 33% | 97% | 8.5% | 0.91 |
| solar | lgbm | fitted | 0.20 | 16% | 97% | 9.9% | 0.92 |
| solar | dayahead | external | 0.19 | 15% | 97% | 14.6% | 0.95 |
| solar | intraday | external | 0.12 | 9.5% | 96% | 11.3% | 0.95 |

The fitted `lgbm` does not beat Elia's day-ahead forecast on median error or top-is-best in either
variant (it has fewer wind rows with error above 0.63). The ladder by median error is
persist, weekahead, lgbm, dayahead, intraday. In solar, nearly every batch has some prediction with
error above 0.63 even for intraday: the dawn and dusk quarter-hours have tiny values, so relative
errors there are large.

## Value shape
Median over test batches:

| variant | n | second / best | within 90% | within 95% | mean / max | Dynkin exact ratio |
|---|---|---|---|---|---|---|
| wind | 96 | 0.990 | 9.5 | 5 | 0.53 | 0.63 |
| solar | 49 | 0.994 | 8 | 5 | 0.51 | 0.63 |

Smooth time series: the best quarter-hour has many near-best neighbours in time (no standout best),
so value is forgiving even when the exact best is missed. In solar the near-best quarters cluster
around midday.

## Caveats
- Order is chronological and values are strongly autocorrelated, far from ROSP; comparisons with
  the random-order guarantees should say so.
- `intraday` is not a legitimate decision-time predictor for later quarters; use it only as an
  upper rung of the quality ladder.
- Elia notes deltas (mostly 100 to 300 MW per quarter-hour, about 10% of the time in 2018 to 2023)
  between offshore "measured and upscaled" and validated metering. History (2022 and 2023) is
  affected; values are estimates, not settlement data.
- Week-ahead issue time is not documented on the portal; we rely on its horizon being longer than
  the day-ahead.
- Solar relative errors at dawn and dusk are large because values are tiny; the daylight filter
  keeps those quarters (both measured and day-ahead are > 0).
- Wind days with 0 MW quarters (9 days in 2023) were dropped rather than repaired.

## Reproduce
`python experiments/datasets_v2/run_renewables.py 0` (seed 0). Downloads about 55 MB once (about
1.5 minutes, sequential with pauses); then about 25 s per variant from the parquet cache
(the loader alone takes about 5 s per variant).
