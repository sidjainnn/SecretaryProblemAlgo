# Dataset card: sports

## Source and license
- football-data.co.uk free match CSVs, `https://www.football-data.co.uk/mmz4281/<season>/<div>.csv`,
  for the Premier League (E0), Bundesliga (D1), Serie A (I1), La Liga (SP1) and Ligue 1 (F1),
  seasons 2014/15 to 2023/24 (50 files), plus the column key `https://www.football-data.co.uk/notes.txt`.
  Published free by football-data.co.uk for personal and research use; attribute the site.
- All 51 files downloaded 2026-12-22 (UTC), cached under `data/raw/sports/` (not committed). The
  SHA-256 of every file is in `meta.json` (`sources`). The parsed match table is cached as
  `data/raw/sports/matches.parquet`, keyed on the file hashes.

## One instance (one hire)
- One batch = every match of the five leagues kicking off in one ISO calendar week (Monday to
  Sunday). The decision: a broadcaster picks one match of the week to feature. `batch_id` is the
  ISO week (for example `2023-W32`), `batch_start` is the Monday.
- n: min 10, median 49, max 88 over all 374 kept weeks (test: min 10, median 50, max 88; a
  weekend round of all five leagues is about 48 matches, weeks with a midweek round are larger).
- Arrival time t = real kickoff time (UK time as published) minus Monday 00:00, divided by 7 days,
  so order is chronological. Matches that share a kickoff time are put in a seeded random order and
  separated by 1e-6 in t. Seasons before 2019/20 have no Time column, so those matches get 15:00:
  50.6% of all rows, all of them in history (0% of test rows).
- History: seasons 2014/15 to 2019/20, 229 weeks (last history week starts 2020-07-27). Test:
  2020/21 to 2023/24, 145 weeks (first test week starts 2020-09-07). Split by season, whole weeks; no
  week contains two seasons (checked in the loader), so history is strictly earlier.
- Dropped: 7 weeks with fewer than 10 matches (31 matches): 2016-W20, 2022-W04 and 2024-W22 (one
  rescheduled match each), 2020-W11 (COVID shutdown), 2020-W20 (Bundesliga restart alone), 2020-W34
  and 2020-W35 (Ligue 1 starting 2020/21 before the other leagues). 1 match with missing shots on target (Ligue 1 2016/17). 2 matches with value 0 (0-0 with no
  shots on target by either side).

## Value
- Realized excitement = FTHG + FTAG + HST + AST: total goals plus total shots on target of both
  teams, a count. Positive for every kept match (the 2 zero-value matches were dropped). Test mean
  by league: 10.6 (La Liga) to 12.7 (Bundesliga).
- Ties: the count ties a lot. 100% of batches have at least one tied value and 20.6% have a tie
  for the maximum. Every value gets `break_ties` noise (uniform in [0, 1e-6 * value), rng
  `default_rng(seed)`), which only orders tied matches at random; the raw count is kept in
  `raw_value`. No other change to values.

## Predictors (weak to strong)
All odds-based predictors map odds to expected excitement in the same way: P(over 2.5) = (1/o) / (1/o + 1/u)
(overround removed proportionally), expected total goals lambda solves P(Poisson(lambda) >= 3) =
P(over 2.5), and value = a + b * lambda with (a, b) fitted by OLS on history matches that have
those odds. Missing odds give NaN.

- `league_avg` (rule): mean history value of the match's league (10.9 for Ligue 1 to 12.3 for the
  Bundesliga). Known before the season.
- `poisson` (rule): multiplicative attack/defence team ratings of "own goals plus own shots on
  target", as in a Poisson log-linear team model, with a per-league home factor (1.10 to 1.14, the
  square root of the history home/away ratio). Ratings are exponentially weighted averages
  (alpha = 0.02, chosen on history only by mean squared error over the grid 0.005 to 0.2), start
  at the league history mean, and are updated only with matches of strictly earlier weeks: all
  matches of a week are predicted first, then the week is added. Ratings carry over from history
  into test, so test predictions use past test weeks too (rule using only the past, not a model
  fitted once). Known before the week starts.
- `odds_open` (external): market average pre-closing over/under 2.5 odds (Betbrain average
  `BbAv>2.5` to 2018/19, market average `Avg>2.5` from 2019/20). Calibration value = 2.35 + 3.34 *
  lambda, fitted on all 6 history seasons (10,854 matches). football-data collects these odds on
  Friday afternoon for weekend games and Tuesday afternoon for midweek games, so each is known
  before its own match kicks off but not always before the first match of the week.
- `pinnacle` (external): the same with Pinnacle pre-closing `P>2.5`, published from 2019/20 only, so
  the calibration (2.24 + 3.44 * lambda) is fitted on the 2019/20 history season (1,722 matches).
- `odds_close` (external): the same with market average closing `AvgC>2.5` (calibration 2.03 + 3.51 *
  lambda, 2019/20, 1,725 matches). Closing odds are known just before each kickoff, NOT before the
  week starts: not all available at decision time. Top rung, an optimistic reference.
- `pinnacle_close` (external): Pinnacle closing `PC>2.5` (calibration 2.48 + 3.35 * lambda, 2019/20),
  same timing caveat as `odds_close`.

Test rows (7,210 matches, 145 weeks):

| predictor | kind | coverage | median rel. error | rows err > 0.63 | batches max err > 0.63 | top pred is best | blind trust |
|---|---|---|---|---|---|---|---|
| league_avg | rule | 100% | 0.238 | 13.7% | 100% | 4.1% | 0.550 |
| poisson | rule | 100% | 0.236 | 14.3% | 100% | 6.2% | 0.652 |
| odds_open | external | 99.97% | 0.239 | 14.5% | 100% | 8.3% | 0.672 |
| pinnacle | external | 99.2% | 0.239 | 15.1% | 100% | 6.2% | 0.639 |
| odds_close | external | 100% | 0.238 | 15.1% | 100% | 9.0% | 0.679 |
| pinnacle_close | external | 99.4% | 0.238 | 14.9% | 100% | 7.6% | 0.647 |

The median relative error barely moves across the ladder (about 0.24): realized goals plus shots on
target are mostly noise around any pre-match expectation. The ranking quality does move: blind trust
goes from 0.55 (league average) to 0.68 (closing odds), and the top prediction is the true best in
4% to 9% of weeks. Every test week has some match with error above 0.63, so Algorithm 1 (ROSP theta
0.63) will switch in almost every batch for every predictor here.

## Value shape
Median test batch: n = 50, second best / best = 0.92, 2 matches within 90% of the best, 1 within
95%, mean / max = 0.52, Dynkin's exact expected ratio 0.60. A moderate standout: the best match is
usually a little ahead of a short list of close rivals, with ties broken at random.

## Caveats
- The predictors are weak in absolute terms; this dataset is a "noisy outcome" regime where even
  the market cannot predict much, which is useful as a contrast to sharper datasets.
- The closing-odds rungs (`odds_close`, `pinnacle_close`) are not all known when the algorithm must
  commit to earlier matches of the week; treat them as an upper reference. `odds_open` and
  `pinnacle` are known before each match's own kickoff but a Friday line postdates a Monday to
  Thursday match of the same week.
- The Pinnacle and closing calibrations use one history season (2019/20, partly played behind
  closed doors), which may explain why the Pinnacle rungs rank slightly worse than the market
  average.
- History kickoff times before 2019/20 are filled with 15:00, so arrival order inside a day is
  random there; test times are real.
- Same-time kickoffs are common (Saturday 15:00 in England), so t is tied in groups that a seeded
  permutation orders.
- Extra summaries: `weekly_n.csv` (n and max value per week) and `league_summary.csv` (per-league
  test mean, share of weekly bests, errors).

## Reproduce
`python experiments/datasets_v2/run_sports.py 0` (seed 0). About 30 s with cached data (the first run
downloads 51 small files with a 1 s pause between them).
