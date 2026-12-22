"""Dataset-specific checks for sports (football broadcast pick, one batch per ISO week)."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from secretary import datasets as D
from secretary.datasets import sports as S

PREDS = ["league_avg", "poisson", "odds_open", "pinnacle", "odds_close", "pinnacle_close"]


@pytest.fixture(scope="module")
def tb():
    return D.load("sports", seed=0)


@pytest.fixture(scope="module")
def raw():
    return S.load_matches()[0]


@pytest.fixture(scope="module")
def base(raw):
    return S.assemble(raw, seed=0)


# ----------------------------------------------------------------------------- batches and n
def test_batch_counts_and_n_as_documented(tb):
    df, bs = tb.df, tb.meta["batch_stats"]
    sizes = df.groupby("batch_id").size()
    assert sizes.min() >= S.MIN_N
    assert [int(sizes.min()), float(sizes.median()), int(sizes.max())] == bs["n_min_median_max"]
    assert 30 <= sizes.median() <= 60
    assert df[df.split == "history"].batch_id.nunique() == bs["history_batches"] == 229
    assert df[df.split == "test"].batch_id.nunique() == bs["test_batches"] == 145
    assert tb.meta["value_changes"]["weeks_dropped_lt_min_n"] == 7


def test_batches_are_iso_weeks_and_t_is_kickoff(tb):
    df = tb.df
    start = pd.to_datetime(df.batch_start)
    assert (start.dt.weekday == 0).all()
    iso = start.dt.isocalendar()
    assert (iso.year.astype(str) + "-W" + iso.week.astype(int).map("{:02d}".format) == df.batch_id).all()
    ko = pd.to_datetime(df.kickoff)
    base = (ko - start) / pd.Timedelta(days=7)
    assert ((df.t - base) >= 0).all() and ((df.t - base) < 1e-4).all()
    assert not df.groupby("batch_id").t.apply(lambda x: x.duplicated().any()).any()
    assert set(df[df.split == "history"].season) == set(S.HISTORY_SEASONS)
    assert not df[df.split == "test"].season.isin(S.HISTORY_SEASONS).any()
    assert tb.meta["batch_stats"]["time_missing_share_test"] == 0.0


# ----------------------------------------------------------------------------- values and ties
def test_values_and_tie_handling(tb):
    df = tb.df
    noise = df.value - df.raw_value
    assert (df.raw_value == np.round(df.raw_value)).all() and (df.raw_value > 0).all()
    assert (noise >= 0).all() and (noise < 1e-6 * np.maximum(df.raw_value, 1)).all()
    raw_ties = df.groupby("batch_id").raw_value.apply(lambda x: x.duplicated().any())
    tied_max = df.groupby("batch_id").raw_value.apply(lambda x: (x == x.max()).sum() > 1)
    vc = tb.meta["value_changes"]
    assert vc["batches_with_any_tie_share"] == pytest.approx(raw_ties.mean())
    assert vc["batches_with_tied_max_share"] == pytest.approx(tied_max.mean())
    assert not df.groupby("batch_id").value.apply(lambda x: x.duplicated().any()).any()


def test_tie_breaking_is_seeded(tb):
    other = D.load("sports", seed=1)
    a, b = tb.df, other.df
    key = ["batch_id", "league", "home", "away"]
    m = a[key + ["value", "raw_value"]].merge(b[key + ["value"]], on=key, suffixes=("", "_1"))
    assert len(m) == len(a)
    assert not np.array_equal(m.value.to_numpy(), m.value_1.to_numpy())
    assert np.allclose(m.value, m.value_1, atol=1e-4)


# ----------------------------------------------------------------------------- odds conversion
def test_odds_conversion_hand_example():
    # lambda = 2.5: P(N <= 2) = e^-2.5 (1 + 2.5 + 3.125) = 0.5438131, so P(over 2.5) = 0.4561869.
    p_under = np.exp(-2.5) * (1 + 2.5 + 2.5 ** 2 / 2)
    assert p_under == pytest.approx(0.5438131, abs=1e-7)
    over, under = 1 / ((1 - p_under) * 1.06), 1 / (p_under * 1.06)  # 6% overround
    p = S.implied_over_prob(over, under)
    assert p == pytest.approx(1 - p_under, abs=1e-12)
    assert S.expected_goals_from_over_prob(p)[0] == pytest.approx(2.5, abs=1e-7)
    # evens 1.90 / 1.90: P(over) = 0.5, lambda solves e^-l (1 + l + l^2/2) = 0.5, l = 2.67406
    lam = S.expected_goals_from_over_prob(S.implied_over_prob(1.9, 1.9))[0]
    assert lam == pytest.approx(2.67406, abs=1e-5)
    assert poisson.cdf(2, lam) == pytest.approx(0.5, abs=1e-9)
    assert np.isnan(S.expected_goals_from_over_prob(S.implied_over_prob(np.nan, 2.0))[0])


def test_odds_predictions_follow_calibration(tb):
    df, cal = tb.df, tb.meta["fitted_constants"]["odds_calibration"]
    for name in S.ODDS_SOURCES:
        c = cal[name]
        ok = df[f"pred_{name}"].notna()
        assert np.allclose(df.loc[ok, f"pred_{name}"], c["intercept"] + c["slope"] * df.loc[ok, f"xg_{name}"])


def test_calibrations_fitted_on_history_only(tb):
    df, cal = tb.df, tb.meta["fitted_constants"]["odds_calibration"]
    # the loader's history rows include the 31 matches of dropped short weeks and exclude nothing
    # else that has counts, so refit from the full prepared table
    m = S.prepare_matches(S.load_matches()[0])
    m, _ = S.build_predictions(m)
    h = m[(m.split == "history") & m.raw_value.notna()]
    for name in S.ODDS_SOURCES:
        a, b = S.fit_linear(h[f"xg_{name}"].to_numpy(), h.raw_value.to_numpy(float))
        assert (a, b) == pytest.approx((cal[name]["intercept"], cal[name]["slope"]))
        assert set(cal[name]["history_seasons_with_odds"]) <= set(S.HISTORY_SEASONS)
    lavg = h.groupby("league").raw_value.mean()
    for lg, v in tb.meta["fitted_constants"]["league_avg"].items():
        assert v == pytest.approx(lavg[lg])


# ----------------------------------------------------------------------------- no leakage
def _perturb_from(raw, week_start):
    """Add 3 home goals and 4 away shots on target to every match kicking off in week_start or later."""
    m = S.prepare_matches(raw)
    late = m.week_start >= pd.Timestamp(week_start)
    keys = set(zip(m.loc[late, "league"], m.loc[late, "home"], m.loc[late, "away"], m.loc[late, "season"]))
    r = raw.copy()
    hit = [k in keys for k in zip(r.league, r.home, r.away, r.season)]
    r.loc[hit, "FTHG"] += 3
    r.loc[hit, "AST"] += 4
    return r


def _keyed(df):
    return df.set_index(["batch_id", "league", "home", "away"]).sort_index()


@pytest.mark.parametrize("which", ["first_test_week", "mid_test_week"])
def test_no_predictor_uses_own_result_or_later_matches(raw, base, which):
    m0 = base[0]
    weeks = sorted(m0[m0.split == "test"].week_start.unique())
    w = weeks[0] if which == "first_test_week" else weeks[len(weeks) // 2]
    m1 = S.assemble(_perturb_from(raw, w), seed=0)[0]
    a, b = _keyed(m0), _keyed(m1)
    # a dropped 0-value match may come back once perturbed; compare on the matches kept in both
    common = a.index.intersection(b.index)
    assert len(common) >= len(a) - 2
    a, b = a.loc[common], b.loc[common]
    assert (b.raw_value[b.week_start >= w] > a.raw_value[a.week_start >= w]).all()  # perturbation took
    upto = a.week_start <= w
    for p in PREDS:
        pd.testing.assert_series_equal(a.loc[upto, f"pred_{p}"], b.loc[upto, f"pred_{p}"])
    # rule and external predictors other than the rating model ignore test results entirely
    for p in ["league_avg", "odds_open", "pinnacle", "odds_close", "pinnacle_close"]:
        pd.testing.assert_series_equal(a[f"pred_{p}"], b[f"pred_{p}"])
    # the rating model does react to the perturbed results, but only from the following week on
    after = a.week_start > w
    assert (a.loc[after, "pred_poisson"] != b.loc[after, "pred_poisson"]).mean() > 0.9


def test_rating_model_uses_only_earlier_weeks(raw):
    """Shuffling the results within a week must not change that week's rating predictions."""
    m = S.prepare_matches(raw).iloc[:3000]
    part_mean = {lg: 5.8 for lg in S.LEAGUES}
    hf = {lg: 1.1 for lg in S.LEAGUES}
    p0 = S.ew_ratings_predict(m, 0.05, part_mean, hf)
    last = m.week_start == m.week_start.max()
    m2 = m.copy()
    m2.loc[last, ["hpart", "apart"]] = 40.0
    p1 = S.ew_ratings_predict(m2, 0.05, part_mean, hf)
    assert np.array_equal(p0, p1)


# ----------------------------------------------------------------------------- labels
def test_predictor_kinds_and_closing_label(tb):
    pr = tb.meta["predictors"]
    assert {p: pr[p]["kind"] for p in PREDS} == {
        "league_avg": "rule", "poisson": "rule", "odds_open": "external", "pinnacle": "external",
        "odds_close": "external", "pinnacle_close": "external"}
    for p in ["odds_close", "pinnacle_close"]:
        assert pr[p]["available_at_decision"] == "not all available at decision time"
        assert "NOT before the week starts" in pr[p]["description"]
    cov = tb.meta["test_coverage"]
    for p in PREDS:
        assert cov[p] > 0.98
