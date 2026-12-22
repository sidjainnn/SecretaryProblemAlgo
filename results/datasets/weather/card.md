# Dataset card: weather

## Source and license
- Open-Meteo free APIs (open-meteo.com), no API key, free for non-commercial use with
  attribution (CC BY 4.0 data; terms at open-meteo.com/en/terms).
  - Observed values: Historical Weather API, `archive-api.open-meteo.com/v1/archive`
    (ERA5 based reanalysis), daily `temperature_2m_max` and `sunshine_duration`.
  - Archived forecasts: Previous Runs API, `previous-runs-api.open-meteo.com/v1/forecast`
    (default `best_match` model), hourly `temperature_2m_previous_dayK` and
    `sunshine_duration_previous_dayK`, K = 1..7. The docs define `_previous_dayK` at valid hour T
    as the value forecast K x 24 hours before T. Most models are archived only from January 2024
    (London has no `_previous_day1` before early February 2024), so windows start on 2024-03-01.
- 20 raw JSON files (one archive and one previous-runs request per city, 2024-01-01 to
  2026-12-13, sent sequentially with a 15 s pause), downloaded 2026-12-22 (UTC). URL and SHA-256
  of every file are in `meta.json` (`sources`). Raw files live in `data/raw/weather/` (not in git);
  the parsed daily table is cached as parquet there.
- Cities (stable to volatile): Singapore, Dubai, Phoenix, Los Angeles, Madrid, Chicago, London,
  Dublin, Reykjavik, Wellington (coordinates in `meta.json`).

## One instance (one hire)
- One batch = one city and one non-overlapping 14-day window. The decision: pick the best day of
  the window to hold an outdoor event. Candidates are the 14 days, n = 14 in every batch.
- Arrival time t = (day index + 0.5) / 14, day index 0..13: real calendar order
  (chronological), because days really are revealed one after another.
- Days are local days of each city with one fixed UTC offset per city (Open-Meteo `timezone=auto`
  applies a single offset per response, so days do not move with daylight saving; the archive and
  previous-runs files use the same offset, which the loader checks).
- Split by window start, the same dates for every city: windows starting before 2025-10-18
  (the first 60% of the span of window starts) are history, the rest test.
  History: 43 windows x 10 cities = 430 batches, 2024-03-01 to 2025-10-10 (last window ends
  2025-10-23). Test: 29 x 10 = 290 batches, 2025-10-24 to 2026-11-20 (last window ends
  2026-12-03). History is strictly earlier, and the last history window ends before the first
  test window starts, so no day is in both.
- Batches dropped: none for the default table (no missing values). Sunshine config: 214 of 720
  windows dropped because some day had zero sunshine (see Value).

## Value
- Default: observed daily maximum 2 m temperature in KELVIN, value = deg C + 273.15. Celsius
  values go down to -14.5 deg C (and up to 46.4 deg C) on test days, so Celsius is not positive.
  Kelvin makes every value > 0 (test minimum 258.65 K). Consequence: all ratios
  (competitive ratio, ratio of sums, prediction error |1 - pred/value|) are measured in Kelvin,
  which compresses them strongly toward 1. A 3 K miss on a 290 K day is an error of only 0.01.
- Config `value="sunshine"`: observed daily sunshine duration in hours (archive seconds / 3600).
  Windows with any zero-sunshine day are dropped (214 of 720; Reykjavik keeps 7 of 72, Dublin
  33, London 39, Phoenix and Dubai 70). History 309, test 197 batches. Predictions below 0.1 h are
  floored to 0.1 h (persist 1.6% of rows, forecast_1day 2.0%, forecast_lead 0.5%,
  forecast_lead_cap7 0.9%, climatology 0%).
- Ties: archive temperatures are rounded to 0.1 deg C, so 68.1% of batches had at least one tied
  pair and 4.4% had a tied maximum (sunshine: 0.8% and 0%). Every value gets `break_ties` noise
  below 1e-6 x value from `default_rng(seed)`. The pre-noise value is kept in
  `value_before_ties` and the raw Celsius (or hours) value in `raw_value`. No other change.

## Predictors (weak to strong)
Window start S is local midnight of day 1; day k is S + k - 1.
- `climatology` (rule): smoothed day-of-year mean (+-15 days, circular) of the observed value for
  that city over dates strictly before the first test window (2025-10-24), so history years only.
  History covers only about 1.8 years, hence the smoothing. Known at window start.
- `persist` (rule): observed value on day S - 1, the same for all 14 days. Known at window start.
- `forecast_lead` (external): day k <= 7 gets the lead-k forecast (`_previous_dayk`): every hour
  of day k is forecast at least 24k hours ahead, so the run was issued no later than 23:00 local
  on day S - 1. Days 8..14: the archive stops at lead 7, so no forecast issued before S exists
  for them, and they get the climatology value. Leads by day: 1, 2, 3, 4, 5, 6, 7, then 0
  (climatology) for days 8..14. Fully known at window start.
- `forecast_lead_cap7` (external): the literal ladder "lead min(k, 7)": leads 1..7 for days 1..7
  and lead 7 for days 8..14. For days 8..14 the forecast is issued inside the window (day k uses
  a run from day k - 7), so it is NOT available at window start for those days. Kept as a quality
  rung only.
- `forecast_1day` (external): the 1-day-ahead forecast for every day. Not available at window
  start; upper rung of the quality ladder only.
- Daily forecast value = max (temperature) or sum (sunshine) of the 24 hourly forecast values of
  the local day. Forecasts are the `best_match` model at the grid point; observations are ERA5,
  so forecasts carry a model and grid bias (mean lead-7 error -0.4 deg C on test days).
- No ensemble predictor: Open-Meteo has no free archive of past ensemble runs. No fitted
  predictor.
- Forecast error by lead on test days (`forecast_error_by_lead.csv`), median |error| in deg C:
  0.7, 0.7, 0.8, 1.0, 1.1, 1.3, 1.5 for leads 1..7.

Test rows, default (Kelvin) table (`predictors.csv`):

| predictor | kind | known at window start | median rel. error | rows err > 0.63 | top pred is best | blind trust |
|---|---|---|---|---|---|---|
| climatology | rule | yes | 0.0069 | 0% | 12.1% | 0.988 |
| persist | rule | yes | 0.0083 | 0% | 10.3% | 0.986 |
| forecast_lead | external | yes | 0.0046 | 0% | 28.3% | 0.994 |
| forecast_lead_cap7 | external | days 1..7 only | 0.0041 | 0% | 35.2% | 0.995 |
| forecast_1day | external | no (day 1 only) | 0.0024 | 0% | 62.8% | 0.999 |

In Kelvin no prediction ever has error above 0.63, so Algorithm 1 never switches on this table.
Random guessing picks the best day with probability 1/14 = 7.1%, so climatology and persistence
are only a little better than chance at ranking days. Per-city numbers are in
`predictors_by_city.csv` (forecast_1day top-is-best ranges from 28% in Singapore, the flattest
climate, to 79% in Phoenix).

Sunshine config, test rows (`predictors_sunshine.csv`):

| predictor | median rel. error | rows err > 0.63 | batches with some err > 0.63 | top pred is best | blind trust |
|---|---|---|---|---|---|
| climatology | 0.117 | 7.9% | 52.8% | 24.9% | 0.864 |
| persist | 0.072 | 13.7% | 55.8% | 22.8% | 0.853 |
| forecast_lead | 0.077 | 9.0% | 54.3% | 18.8% | 0.932 |
| forecast_lead_cap7 | 0.037 | 10.5% | 57.9% | 32.5% | 0.915 |
| forecast_1day | 0.060 | 8.1% | 48.7% | 47.7% | 0.979 |

## Value shape
Default (Kelvin), median over 290 test batches: n = 14, second best / best = 0.998, all 14 days
within 90% of the best and 14 within 95%, mean / max = 0.988, Dynkin's exact expected ratio
0.631. In Kelvin every day is near-best, so any algorithm scores close to 1 and the instance says
little about worst-case behaviour; the ratio differences between algorithms will be tiny.
Sunshine (197 test batches): second / best = 0.997, 10 within 90%, 8 within 95%, mean / max =
0.888, Dynkin 0.630: still many near-best days (clear days cluster near full day length), with a
low tail on cloudy days.

## Caveats
- Kelvin compresses every ratio toward 1 (see Value); compare algorithms by differences, or use
  the sunshine config, rather than reading absolute ratios.
- `forecast_lead_cap7` (days 8..14) and `forecast_1day` (days 2..14) use forecasts issued after the
  window starts. They are quality-ladder rungs, not deployable predictors. Only `climatology`,
  `persist` and `forecast_lead` are fully known before the decision period.
- Climatology uses only about 1.8 years of history (the forecast archive starts in 2024 and the
  split is inside the same span), so it is noisy. A longer ERA5 climatology from pre-2024 years
  would be legitimate but was not used, to keep "history years only" literal.
- `sunshine_duration_previous_dayK` works on the Previous Runs API but is not listed in its docs.
  For sunshine, median relative error is lower for leads 2..7 than for lead 1, while lead 1 still
  ranks days best; we did not investigate the cause (likely a lead-dependent model bias).
- The sunshine table keeps only windows with no zero-sunshine day, so it over-represents sunny
  cities and seasons (Reykjavik 7 windows, Phoenix 70).
- Batches from the 10 cities share dates, so test batches are correlated across cities
  (the same weather regimes, same season). 290 test batches are not 290 independent draws.
- Forecasts (best_match model grid point) and observations (ERA5 grid point) differ in grid and
  model, which adds a small systematic error unrelated to forecast skill.

## Reproduce
`python experiments/datasets_v2/run_weather.py 0` (seed 0). First run downloads 20 files
(about 40 minutes: each previous-runs request takes several minutes server side; one timed out
once and succeeded on retry). From cache: about 15 s for the profile plus the sunshine extras.
