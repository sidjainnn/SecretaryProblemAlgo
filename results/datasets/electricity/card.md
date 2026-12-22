# Dataset card: electricity

## Source and license
- NYISO (New York Independent System Operator) public MIS archives, monthly zip files of daily
  CSVs, zone level:
  - real-time: `http://mis.nyiso.com/public/csv/rtlbmp/YYYYMM01rtlbmp_zone_csv.zip`
    (hourly integrated real-time zonal LBMP, the hourly time-weighted average of the 5-minute prices)
  - day-ahead: `http://mis.nyiso.com/public/csv/damlbmp/YYYYMM01damlbmp_zone_csv.zip`
    (hourly day-ahead zonal LBMP)
- Months 2020-12 to 2024-12 (49 months x 2 files = 98 files, about 12 MB). 2020-12 is used only
  as warm-up for the lagged predictors; it contributes no batches.
- Publicly posted market data; NYISO publishes no explicit open license, so use is subject to the
  NYISO website terms of use (research use, with attribution to NYISO).
- Downloaded 2026-12-22 (UTC file date). URL, date and SHA-256 of all 98 files are in `meta.json`
  (`sources`); `tests/test_datasets_interface.py` rechecks every hash against the cached files.

## One instance (one hire)
- One batch = one zone-day. Decision: sell 1 MWh once during that day, at one of its 24 hours.
  n = 24 in every batch.
- Zones: N.Y.C. (`NYC`), WEST, CAPITL, LONGIL (New York City, western upstate, Albany area,
  Long Island; they differ in level, congestion and how often prices go negative: WEST most often).
- Arrival time t = (hour + 0.5) / 24, real clock order (chronological, not random). Hours are
  NYISO prevailing Eastern time. batch_id like `NYC-2023-07-14`, batch_start = that ISO date.
- Split by whole days: history = 2021-01-01 to 2022-12-31 (2,828 batches), test = 2023-01-01 to
  2024-12-31 (2,875 batches). History is strictly earlier; it contains the 2022 price spike, so
  history prices are higher and more volatile than test prices (median real-time price by zone
  $34 to $57/MWh in history vs $25 to $31/MWh in test).
- Zone-days in the period: 5,844 (4 zones x 1,461 days). Dropped:
  - 32 DST days (23 or 25 published hours; 2 per year x 4 years x 4 zones).
  - 109 zone-days (1.9% of the 5,812 complete 24-hour zone-days) with at least one real-time price
    <= 0 (main table only).
  - 0 incomplete days.
- Per zone and split counts: `batches_by_zone.csv`.

## Value
- Integrated hourly real-time zonal LBMP of that hour, in $/MWh, as published (2 decimals).
- Positivity, main table (default): keep only zone-days whose 24 real-time prices are all > 0
  (drops 109 zone-days, listed above). No value is clipped.
- Positivity, `floor=1.0` variant (`D.load("electricity", floor=1.0)`): keep all 5,812 24-hour
  zone-days (2,904 history, 2,908 test); values below $1/MWh are set to $1/MWh. This changes 0.18%
  of hours, in 2.5% of batches (mostly WEST). Its predictor table is `predictors_floor.csv`.
- Ties: prices have 2 decimals, so equal prices within a day occur. Batches with any repeated
  value get `break_ties` noise (uniform in [0, 1e-6) times max(|v|, 1), rng seeded with the load
  seed) on all 24 values: 11.6% of batches in the main table (12.2% in the floor variant). No
  other value changes. Columns `value_raw`, `floored` and `tie_jitter` record the original price
  and which rows changed.
- After tie-breaking, no batch has a near-tied maximum.

## Predictors (weak to strong)
Predictions <= 0 (for example a negative day-ahead price) are set to NaN in the main table; in the
floor variant they are floored at $1/MWh, the same way as values. Each row carries an
`issued_<name>` timestamp; the tests check it is never after 00:00 of the decision day.

- `persist` (rule): real-time price of the same zone and hour on the previous day. Issued at the
  end of that hour yesterday (at the latest 00:00 of the decision day, for hour 23). NaN after a
  DST day for the missing hour (0.07% of test rows are NaN, including nonpositive values).
- `seasonal` (rule): mean real-time price at the same zone and hour over the previous 28 days
  (needs at least 24 of them). Issued with the same timing as `persist`.
- `dayahead` (external): the official NYISO day-ahead zonal LBMP for that zone and hour. The
  day-ahead market for day D closes on the morning of D - 1 and NYISO posts its results by about
  11:00 Eastern on D - 1, so the price is known about 13 hours before the day starts. Recorded
  issue time: D - 1 at 11:00.
- `lgbm` (fitted): LightGBM regression (400 trees, learning rate 0.03, 31 leaves, fixed seed,
  deterministic single thread) of the real-time price on day-ahead price, persist, seasonal, hour,
  weekday, month and zone (categorical). Trained only on history: every zone-hour of a 24-hour
  day from 2021-01-01 to 2022-12-31 (69,696 rows, raw target including prices <= 0, same model for
  both configs). train_end = 2022-12-31, before the first test day 2023-01-01. Issue time: the
  later of its inputs, at most 00:00 of the decision day. A test refits the model after deleting
  every test-period real-time price from the raw data and reproduces `pred_lgbm` exactly.

Test rows, main table (`predictors.csv`):

| predictor | kind | median rel. error | rows err > 0.63 | batches max err > 0.63 | top pred is best | blind trust |
|---|---|---|---|---|---|---|
| persist | rule | 0.194 | 10.5% | 65.5% | 11.8% | 0.558 |
| seasonal | rule | 0.245 | 18.1% | 67.3% | 14.6% | 0.625 |
| dayahead | external | 0.159 | 7.4% | 47.2% | 20.2% | 0.666 |
| lgbm | fitted | 0.160 | 7.7% | 49.1% | 19.2% | 0.663 |

The floor variant gives the same numbers to within 0.01. The fitted model does not beat the
official day-ahead price: real-time prices are dominated by day-ahead plus unforecastable
real-time events, and our features add little to day-ahead. Seasonal has a larger typical error
than persist but ranks the hours better (it captures the daily shape, not yesterday's level).
Even the best predictor has some hour with error above 0.63 in about half of the test days.

## Value shape
Median over 2,875 test batches: n = 24, second best / best = 0.907, 2 hours within 90% of the
best, 1 within 95%, mean / max = 0.61, Dynkin's exact expected ratio (random order) 0.59. A few
peak hours (morning or evening) usually stand out moderately above the rest; on some days one
spike hour dominates (second / best as low as 0.07, mean / max as low as 0.07).

## Caveats
- Order is chronological and strongly structured (prices follow a daily shape), so it is not
  ROSP. The Dynkin figure in `shape.csv` is the expectation over random orders, not what Dynkin
  gets in real clock order.
- Candidates within a day are highly correlated, and the 4 zones on the same day are strongly
  correlated with each other (same weather and system conditions), so the 2,875 test batches are
  far from independent.
- History (2021 to 2022, including the 2022 gas-price spike) has a different price level than
  test (2023 to 2024). This is a real distribution shift that hurts fitted and seasonal predictors.
- Dropping days with nonpositive prices removes some of the most volatile days (mostly WEST); the
  floor variant keeps them for comparison.
- The day-ahead publication time (about 11:00 Eastern the day before) is NYISO's normal schedule;
  rare late postings are not checked per day. Either way it is known well before 00:00.
- Persist for hour 23 uses yesterday's last hour, which ends exactly at 00:00; integrated
  real-time prices are posted shortly after each hour, so in practice it may be a few minutes
  late for a seller acting at midnight. It is still known long before the decision on hour 23.
- ERCOT was not added.

## Reproduce
`python experiments/datasets_v2/run_electricity.py 0` (seed 0). First run downloads 98 files
sequentially with a 1 s pause (about 2 minutes); afterwards the loader takes about 10 s from the
parquet cache in `data/raw/electricity/`, and the full profiling script (both configs plus the
shape table) about 3 minutes.
