"""Football broadcast pick: choose one match per calendar week to feature (top 5 European leagues).

Source: football-data.co.uk free CSVs (https://www.football-data.co.uk/mmz4281/<season>/<div>.csv)
for the Premier League (E0), Bundesliga (D1), Serie A (I1), La Liga (SP1) and Ligue 1 (F1), seasons
2014/15 to 2023/24. Raw files are cached under data/raw/sports/; the parsed match table is cached as
data/raw/sports/matches.parquet.

One batch = all matches of the five leagues kicking off in one ISO calendar week (Monday to Sunday).
Weeks with fewer than MIN_N matches are dropped. Arrival time t = kickoff time (UK time, as published)
minus Monday 00:00, divided by 7 days (chronological order). Seasons before 2019/20 have no kickoff
time column, so their matches get 15:00. Matches with the same kickoff are put in a seeded random order
and separated by 1e-6 in t so the order is strict.

Value: realized excitement = FTHG + FTAG + HST + AST (goals plus shots on target, both teams), an
integer count, so ties are broken with break_ties and a seeded rng.

Split: history = seasons 2014/15 to 2019/20, test = 2020/21 to 2023/24 (whole weeks; the seasons do
not share a week, checked below).

Predictors (weak to strong):
  league_avg      rule      mean history value of the match's league
  poisson         rule      exponentially weighted attack/defence team ratings (multiplicative,
                            Poisson-style) with a per-league home factor, updated only with matches
                            strictly before the batch week; constants (home factor, league means,
                            smoothing) come from history
  odds_open       external  market-average pre-closing over/under 2.5 odds (BbAv before 2019/20,
                            Avg after), converted to expected goals by inverting a Poisson total-goals
                            model, then to expected excitement by a linear calibration fitted on history
  pinnacle        external  the same with Pinnacle pre-closing odds (P>2.5), from 2019/20
  odds_close      external  the same with market-average closing odds (AvgC>2.5): known just before
                            each kickoff, NOT before the week starts
  pinnacle_close  external  the same with Pinnacle closing odds (PC>2.5), same timing caveat
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson as _poisson

from . import DatasetTable, break_ties, fetch, raw_path, register

BASE = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
NOTES_URL = "https://www.football-data.co.uk/notes.txt"
LEAGUES = ("E0", "D1", "I1", "SP1", "F1")
SEASONS = ("1415", "1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324")
HISTORY_SEASONS = SEASONS[:6]
MIN_N = 10
DEFAULT_TIME = "15:00"
ALPHA_GRID = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
# (predictor, over column, under column); odds_open uses BbAv before 2019/20 and Avg afterwards
ODDS_SOURCES = {
    "odds_open": (("Avg>2.5", "Avg<2.5"), ("BbAv>2.5", "BbAv<2.5")),
    "pinnacle": (("P>2.5", "P<2.5"),),
    "odds_close": (("AvgC>2.5", "AvgC<2.5"),),
    "pinnacle_close": (("PC>2.5", "PC<2.5"),),
}
PARSED_VERSION = 1


# ----------------------------------------------------------------------------- raw data
def _download_all(sleep: float = 1.0) -> list[dict]:
    """Fetch every CSV (sequential, short pause after each real download). Returns source records."""
    recs = []
    for s in SEASONS:
        for d in LEAGUES:
            fn = f"{s}_{d}.csv"
            new = not os.path.exists(raw_path("sports", fn))
            recs.append(fetch(BASE.format(season=s, div=d), "sports", fn))
            if new:
                time.sleep(sleep)
    recs.append(fetch(NOTES_URL, "sports", "notes.txt"))
    return recs


def _parse_dates(s: pd.Series) -> pd.Series:
    a = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    b = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return a.fillna(b)


def _parse_file(path: str, season: str, league: str) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="latin-1")
    raw = raw[raw.Date.notna() & raw.HomeTeam.notna()].copy()
    out = pd.DataFrame({
        "season": season, "league": league,
        "date": _parse_dates(raw.Date).values,
        "time_raw": raw["Time"].values if "Time" in raw else np.full(len(raw), None, dtype=object),
        "home": raw.HomeTeam.astype(str).values, "away": raw.AwayTeam.astype(str).values,
    })
    for c in ("FTHG", "FTAG", "HST", "AST"):
        out[c] = pd.to_numeric(raw[c], errors="coerce").values if c in raw else np.nan
    for pred, alts in ODDS_SOURCES.items():
        over = np.full(len(raw), np.nan)
        under = np.full(len(raw), np.nan)
        for oc, uc in alts:
            if oc in raw and uc in raw:
                o = pd.to_numeric(raw[oc], errors="coerce").to_numpy(float)
                u = pd.to_numeric(raw[uc], errors="coerce").to_numpy(float)
                fill = np.isnan(over)
                over[fill], under[fill] = o[fill], u[fill]
        out[f"{pred}_over"], out[f"{pred}_under"] = over, under
    return out


def load_matches() -> tuple[pd.DataFrame, list[dict]]:
    """All matches (one row per match) and the source records; parsed table cached as parquet."""
    recs = _download_all()
    cache = raw_path("sports", "matches.parquet")
    key = f"v{PARSED_VERSION}:" + ",".join(r["sha256"][:12] for r in recs)
    if os.path.exists(cache):
        m = pd.read_parquet(cache)
        if "cache_key" in m.columns and len(m) and m.cache_key.iloc[0] == key:
            return m.drop(columns="cache_key"), recs
    parts = [_parse_file(raw_path("sports", f"{s}_{d}.csv"), s, d) for s in SEASONS for d in LEAGUES]
    m = pd.concat(parts, ignore_index=True)
    m["cache_key"] = key
    m.to_parquet(cache, index=False)
    return m.drop(columns="cache_key"), recs


# ----------------------------------------------------------------------------- odds conversion
def implied_over_prob(over_odds, under_odds):
    """P(over 2.5) with the overround removed proportionally: (1/o) / (1/o + 1/u)."""
    io, iu = 1.0 / np.asarray(over_odds, float), 1.0 / np.asarray(under_odds, float)
    return io / (io + iu)


def expected_goals_from_over_prob(p) -> np.ndarray:
    """Invert P(N >= 3) = p for N ~ Poisson(lambda) total goals. NaN in, NaN out."""
    p = np.atleast_1d(np.asarray(p, float))
    out = np.full(p.shape, np.nan)
    for i, pi in enumerate(p):
        if np.isfinite(pi) and 0 < pi < 1:
            out[i] = brentq(lambda lam: _poisson.sf(2, lam) - pi, 1e-6, 30.0, xtol=1e-10)
    return out


def fit_linear(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """OLS y = a + b x on the finite rows."""
    ok = np.isfinite(x) & np.isfinite(y)
    b, a = np.polyfit(x[ok], y[ok], 1)
    return float(a), float(b)


# ----------------------------------------------------------------------------- team ratings (rule)
def ew_ratings_predict(m: pd.DataFrame, alpha: float, league_part_mean: dict, home_factor: dict) -> np.ndarray:
    """Expected excitement from exponentially weighted attack/defence ratings.

    Each team's part of the value (own goals + own shots on target) is modelled as
    att[team] * dfn[opponent] / mean * home_factor (home) or / home_factor (away), as in a Poisson
    log-linear team model. Ratings start at the league's history mean part. A match's prediction uses
    only matches from strictly earlier ISO weeks: all matches of a week are predicted first, then
    the ratings are updated with that week's matches (those with complete counts) in kickoff order.
    Expects m sorted by kickoff with columns league, home, away, week_start, hpart, apart."""
    att, dfn = {}, {}
    pred = np.full(len(m), np.nan)
    lg = m.league.to_numpy()
    hm, aw = m.home.to_numpy(), m.away.to_numpy()
    hp, ap = m.hpart.to_numpy(float), m.apart.to_numpy(float)
    wk = m.week_start.to_numpy()
    idx_by_week = pd.Series(np.arange(len(m))).groupby(wk, sort=True).apply(list)
    for _, rows in idx_by_week.items():
        for i in rows:
            L, mu, hf = lg[i], league_part_mean[lg[i]], home_factor[lg[i]]
            ah, dh = att.get((L, hm[i]), mu), dfn.get((L, hm[i]), mu)
            aa, da = att.get((L, aw[i]), mu), dfn.get((L, aw[i]), mu)
            pred[i] = ah * da / mu * hf + aa * dh / mu / hf
        for i in rows:
            if not (np.isfinite(hp[i]) and np.isfinite(ap[i])):
                continue
            L, mu, hf = lg[i], league_part_mean[lg[i]], home_factor[lg[i]]
            kh, ka = (L, hm[i]), (L, aw[i])
            ah, dh = att.get(kh, mu), dfn.get(kh, mu)
            aa, da = att.get(ka, mu), dfn.get(ka, mu)
            # venue-neutral observed parts, scaled by the opponent's rating (multiplicative model)
            h_obs, a_obs = hp[i] / hf, ap[i] * hf
            att[kh] = (1 - alpha) * ah + alpha * h_obs * mu / da
            dfn[ka] = (1 - alpha) * da + alpha * h_obs * mu / ah
            att[ka] = (1 - alpha) * aa + alpha * a_obs * mu / dh
            dfn[kh] = (1 - alpha) * dh + alpha * a_obs * mu / aa
    return pred


def _history_constants(m: pd.DataFrame) -> tuple[dict, dict]:
    h = m[(m.split == "history") & m.hpart.notna() & m.apart.notna()]
    g = h.groupby("league")
    mh, ma = g.hpart.mean(), g.apart.mean()
    part_mean = ((mh + ma) / 2).to_dict()
    home_factor = np.sqrt(mh / ma).to_dict()
    return part_mean, home_factor


def _choose_alpha(m: pd.DataFrame, part_mean, home_factor) -> dict:
    """Mean squared error of the rating predictor on history rows for each alpha in the grid (the
    predictor targets the expected count, so squared error is the natural criterion). Uses history
    matches only, so the choice does not look at test."""
    h = m[m.split == "history"]
    res = {}
    for a in ALPHA_GRID:
        p = ew_ratings_predict(h, a, part_mean, home_factor)
        ok = h.raw_value.notna().to_numpy()
        res[a] = float(np.mean((p[ok] - h.raw_value.to_numpy()[ok]) ** 2))
    return res


# ----------------------------------------------------------------------------- assembly
def prepare_matches(m: pd.DataFrame) -> pd.DataFrame:
    """Kickoff, ISO week, split, raw value; sorted by kickoff. Pure function of the match table."""
    m = m.copy()
    tr = m.time_raw.astype(object)
    m["time_missing"] = tr.isna() | (tr.astype(str).str.strip().isin(["", "nan", "None"]))
    tstr = np.where(m.time_missing, DEFAULT_TIME, tr.astype(str).str.strip())
    m["kickoff"] = pd.to_datetime(m.date.dt.strftime("%Y-%m-%d") + " " + pd.Series(tstr, index=m.index),
                                  format="%Y-%m-%d %H:%M")
    m["week_start"] = m.kickoff.dt.normalize() - pd.to_timedelta(m.kickoff.dt.weekday, unit="D")
    iso = m.week_start.dt.isocalendar()
    m["batch_id"] = iso.year.astype(str) + "-W" + iso.week.astype(int).map("{:02d}".format)
    m["split"] = np.where(m.season.isin(HISTORY_SEASONS), "history", "test")
    m["hpart"] = m.FTHG + m.HST
    m["apart"] = m.FTAG + m.AST
    m["raw_value"] = m.hpart + m.apart
    return m.sort_values(["kickoff", "league", "home"], kind="mergesort").reset_index(drop=True)


def build_predictions(m: pd.DataFrame, alpha: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Add pred_<name> columns to the prepared match table. Every fitted constant uses history rows
    only; the rating predictor uses only matches from earlier weeks. Returns (table, info)."""
    m = m.copy()
    hist = m[(m.split == "history") & m.raw_value.notna()]
    league_avg = hist.groupby("league").raw_value.mean().to_dict()
    m["pred_league_avg"] = m.league.map(league_avg).astype(float)
    part_mean, home_factor = _history_constants(m)
    alpha_scores = _choose_alpha(m, part_mean, home_factor)
    if alpha is None:  # smoothing chosen on history rows only
        alpha = min(alpha_scores, key=alpha_scores.get)
    m["pred_poisson"] = ew_ratings_predict(m, alpha, part_mean, home_factor)
    calib = {}
    for name in ODDS_SOURCES:
        p = implied_over_prob(m[f"{name}_over"], m[f"{name}_under"])
        lam = expected_goals_from_over_prob(p)
        m[f"xg_{name}"] = lam
        h = (m.split == "history").to_numpy() & m.raw_value.notna().to_numpy()
        a, b = fit_linear(lam[h], m.raw_value.to_numpy(float)[h])
        calib[name] = {"intercept": a, "slope": b, "n_history_rows": int(np.isfinite(lam[h]).sum()),
                       "history_seasons_with_odds": sorted(m.season[h & np.isfinite(lam)].unique().tolist())}
        m[f"pred_{name}"] = a + b * lam
    info = {"league_avg": league_avg, "part_mean": part_mean, "home_factor": home_factor,
            "alpha": alpha, "alpha_history_scores": alpha_scores, "calibration": calib}
    return m, info


def assemble(m_raw: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Match table -> candidate table (one row per kept match) plus statistics for meta."""
    m = prepare_matches(m_raw)
    seasons_per_week = m.groupby("batch_id").season.nunique()
    if (seasons_per_week > 1).any():
        raise ValueError(f"weeks spanning two seasons: {list(seasons_per_week[seasons_per_week > 1].index)}")
    m, info = build_predictions(m)
    stats = {"matches_total": int(len(m))}
    miss = m.raw_value.isna()
    stats["dropped_missing_counts"] = int(miss.sum())
    m = m[~miss]
    zero = m.raw_value <= 0
    stats["dropped_zero_value"] = int(zero.sum())
    m = m[~zero]
    size = m.groupby("batch_id").batch_id.transform("size")
    small = m[size < MIN_N]
    stats["weeks_dropped_lt_min_n"] = int(small.batch_id.nunique())
    stats["matches_in_dropped_weeks"] = int(len(small))
    m = m[size >= MIN_N].copy()
    m = m.sort_values(["week_start", "kickoff", "league", "home"], kind="mergesort").reset_index(drop=True)

    rng = np.random.default_rng(seed)
    tvals, values, order = np.empty(len(m)), np.empty(len(m)), np.empty(len(m), int)
    tie_any, tie_max = [], []
    week = pd.Timedelta(days=7)
    for b, g in m.groupby("batch_id", sort=False):
        ix = g.index.to_numpy()
        base = ((g.kickoff - g.week_start) / week).to_numpy(float)
        # seeded random order within simultaneous kickoffs, separated by 1e-6
        perm = rng.permutation(len(ix))
        key = np.lexsort((perm, base))
        rank_in_slot = np.empty(len(ix))
        slot_counts: dict = {}
        for j in key:
            r = slot_counts.get(base[j], 0)
            rank_in_slot[j] = r
            slot_counts[base[j]] = r + 1
        tvals[ix] = base + rank_in_slot * 1e-6
        v = g.raw_value.to_numpy(float)
        tie_any.append(bool(pd.Series(v).duplicated().any()))
        tie_max.append(bool((v == v.max()).sum() > 1))
        values[ix] = break_ties(v, rng)
    m["t"], m["value"] = tvals, values
    m = m.sort_values(["week_start", "t"], kind="mergesort").reset_index(drop=True)

    sizes = m.groupby("batch_id").size()
    stats.update({
        "time_missing_share": float(m.time_missing.mean()),
        "time_missing_share_test": float(m[m.split == "test"].time_missing.mean()),
        "batches_with_any_tie_share": float(np.mean(tie_any)),
        "batches_with_tied_max_share": float(np.mean(tie_max)),
        "n_min_median_max": [int(sizes.min()), float(sizes.median()), int(sizes.max())],
        "history_batches": int(m[m.split == "history"].batch_id.nunique()),
        "test_batches": int(m[m.split == "test"].batch_id.nunique()),
    })
    stats.update(info)
    return m, stats


@register("sports")
def load(seed: int = 0, **config) -> DatasetTable:
    m_raw, recs = load_matches()
    m, st = assemble(m_raw, seed=seed)
    preds = ["league_avg", "poisson", "odds_open", "pinnacle", "odds_close", "pinnacle_close"]
    df = pd.DataFrame({
        "batch_id": m.batch_id.values,
        "batch_start": m.week_start.dt.strftime("%Y-%m-%d").values,
        "t": m.t.values,
        "value": m.value.values,
        "split": m.split.values,
        **{f"pred_{p}": m[f"pred_{p}"].values.astype(float) for p in preds},
        "raw_value": m.raw_value.values,
        "league": m.league.values, "season": m.season.values,
        "home": m.home.values, "away": m.away.values,
        "kickoff": m.kickoff.dt.strftime("%Y-%m-%dT%H:%M").values,
        "time_missing": m.time_missing.values,
        **{f"xg_{p}": m[f"xg_{p}"].values for p in ODDS_SOURCES},
    })
    hist_end = df[df.split == "history"].batch_start.max()
    first_test = df[df.split == "test"].batch_start.min()
    cov = {p: float(df.loc[df.split == "test", f"pred_{p}"].notna().mean()) for p in preds}
    cal = st["calibration"]

    def odds_desc(name, cols, when):
        c = cal[name]
        return (f"{cols}: P(over 2.5) with overround removed, inverted through a Poisson total-goals "
                f"model to expected goals lambda, then value = {c['intercept']:.3f} + {c['slope']:.3f} * lambda "
                f"(OLS on history rows with these odds, seasons {','.join(c['history_seasons_with_odds'])}). {when}")

    pre = ("Pre-closing odds, collected by football-data on Friday afternoon for weekend games and Tuesday "
           "afternoon for midweek games: known before the match's own kickoff (so before its arrival), "
           "but a Friday line is not known before a Monday to Thursday match of the same week.")
    close = ("Closing odds: known just before each kickoff, NOT before the week starts; not all available "
             "at decision time for earlier matches of the week. Top rung, an optimistic upper reference.")
    meta = {
        "name": "sports",
        "description": ("Top 5 European football leagues (E0, D1, I1, SP1, F1), 2014/15 to 2023/24. One batch "
                        "= all matches kicking off in one ISO calendar week; the broadcaster features one match."),
        "value_definition": ("realized excitement = FTHG + FTAG + HST + AST (total goals plus total shots on "
                             "target), an integer count, plus break_ties noise (scale 1e-6, seeded rng)"),
        "order": "chronological",
        "sources": recs,
        "predictors": {
            "league_avg": {"description": "mean history value of the match's league", "kind": "rule",
                           "trained_on": "history", "train_end": hist_end},
            "poisson": {"description": (f"exponentially weighted (alpha={st['alpha']}) multiplicative attack/"
                                        "defence ratings of goals plus shots on target with a per-league home "
                                        "factor, updated only with matches from strictly earlier weeks (carried "
                                        "over from history into test); constants from history"),
                        "kind": "rule", "trained_on": "history", "train_end": hist_end},
            "odds_open": {"description": odds_desc("odds_open", "Market average BbAv>2.5 (to 2018/19) / Avg>2.5", pre),
                          "kind": "external", "trained_on": "history", "train_end": hist_end,
                          "available_at_decision": True},
            "pinnacle": {"description": odds_desc("pinnacle", "Pinnacle P>2.5 (from 2019/20)", pre),
                         "kind": "external", "trained_on": "history", "train_end": hist_end,
                         "available_at_decision": True},
            "odds_close": {"description": odds_desc("odds_close", "Market average closing AvgC>2.5 (from 2019/20)", close),
                           "kind": "external", "trained_on": "history", "train_end": hist_end,
                           "available_at_decision": "not all available at decision time"},
            "pinnacle_close": {"description": odds_desc("pinnacle_close", "Pinnacle closing PC>2.5 (from 2019/20)", close),
                               "kind": "external", "trained_on": "history", "train_end": hist_end,
                               "available_at_decision": "not all available at decision time"},
        },
        "value_changes": {
            "matches_total": st["matches_total"],
            "dropped_missing_counts": st["dropped_missing_counts"],
            "dropped_zero_value": st["dropped_zero_value"],
            "weeks_dropped_lt_min_n": st["weeks_dropped_lt_min_n"],
            "matches_in_dropped_weeks": st["matches_in_dropped_weeks"],
            "batches_with_any_tie_share": st["batches_with_any_tie_share"],
            "batches_with_tied_max_share": st["batches_with_tied_max_share"],
            "tie_breaking": "break_ties(scale=1e-6) on every value with np.random.default_rng(seed)",
        },
        "batch_stats": {"min_n": MIN_N, "n_min_median_max": st["n_min_median_max"],
                        "history_batches": st["history_batches"], "test_batches": st["test_batches"],
                        "history_seasons": list(HISTORY_SEASONS),
                        "test_seasons": [s for s in SEASONS if s not in HISTORY_SEASONS],
                        "first_test_batch_start": first_test, "last_history_batch_start": hist_end,
                        "time_missing_share": st["time_missing_share"],
                        "time_missing_share_test": st["time_missing_share_test"]},
        "test_coverage": cov,
        "fitted_constants": {"league_avg": st["league_avg"], "league_part_mean": st["part_mean"],
                             "home_factor": st["home_factor"], "alpha": st["alpha"],
                             "alpha_history_mse": {str(k): v for k, v in st["alpha_history_scores"].items()},
                             "odds_calibration": cal},
        "seed": seed,
        "notes": ("Kickoff times are UK time as published. Seasons before 2019/20 have no Time column, so those "
                  "matches get 15:00 (history only). Simultaneous kickoffs are ordered by a seeded permutation "
                  "and separated by 1e-6 in t."),
    }
    return DatasetTable(df, meta)
