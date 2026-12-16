"""Transport strikes in the demand formula: a fact of the day like rain and holidays. The terms are there
whenever the calendar has the strike hours, and a calendar without them gives the formula of before."""

import pickle

import numpy as np
import pytest

from scm.behavior.data import ATM_BANDS, hour_shares, strike_hours, strike_values
from scm.behavior.demand import DEFAULT_TERMS, DemandFormula, default_terms, time_design
from scm.behavior.giornate import day_spec
from scm.behavior.scenario import calendar_days, check_levers, day_frame, export_formulas, scenario_day
from tests.citymapper.test_behavior import _fitted, synthetic_tables

STRIKE_DAYS = (4, 15, 23, 38, 51, 66, 79)       # working days of the synthetic calendar, on several weekdays
RAIL_DAYS = (9, 30, 58)
TRUE_STRIKE = np.log(2.0)


def tables_with_strikes(days=90, seed=2, strike_effect=TRUE_STRIKE, metro_effect=0.0):
    """The synthetic city with strike days in its calendar, and rides that double in the strike hours (with
    `metro_effect`, more so where the metro feature is high)."""
    t, rng = synthetic_tables(days=days, seed=seed)
    D, C = len(t.dates), len(t.cells)
    hours = np.full(D, np.nan, dtype=object)
    hours[list(STRIKE_DAYS)] = ATM_BANDS
    t.daily["strike_atm_hours"] = hours
    t.daily["strike_rail"] = np.isin(np.arange(D), RAIL_DAYS).astype(int)
    strike = strike_values(t.daily, "strike")
    hour_shape = np.log(0.2 + np.sin(np.pi * np.arange(24) / 24) ** 2)
    eta = (hour_shape[None, :] + strike_effect * strike)[:, :, None] + (0.4 * t.z[:, 0])[None, None, :]
    eta = eta + metro_effect * strike[:, :, None] * t.z[:, t.z_names.index("stops_metro")][None, None, :]
    present = rng.uniform(0.3, 1.0, (D, 24, C))
    t.starts = rng.poisson(present * np.exp(eta)).astype(np.float32)
    return t, present


def formula(t, terms=None):
    return DemandFormula(cell_cols=list(range(t.z.shape[1])), use_interactions=False, alpha_cell=1.0,
                         device="cpu", time_terms=terms)


def test_hour_shares_follow_the_bands():
    share = hour_shares(ATM_BANDS)                       # 08:45-15:00 and 18:00-24:00
    assert share[8] == pytest.approx(0.25) and share[9:15].tolist() == [1.0] * 6
    assert share[15:18].tolist() == [0.0] * 3 and share[18:].tolist() == [1.0] * 6 and share[:8].sum() == 0
    assert hour_shares("08:45-12:45").sum() == pytest.approx(4.0)
    assert not hour_shares(float("nan")).any() and not hour_shares("").any()      # an empty cell of the calendar
    for wrong in ("18:00-08:00", "morning"):
        with pytest.raises(ValueError, match="HH:MM-HH:MM"):
            hour_shares(wrong)
    assert strike_hours(True) == ATM_BANDS and strike_hours(" 08:45-12:45 ") == "08:45-12:45"
    assert strike_hours(False) == strike_hours(None) == strike_hours(float("nan")) == ""


def test_strike_values_of_a_calendar():
    t, _ = tables_with_strikes()
    strike, evening = strike_values(t.daily, "strike"), strike_values(t.daily, "strike_evening")
    rest, rail = strike_values(t.daily, "strike_rest"), strike_values(t.daily, "rail")
    on = np.isin(np.arange(len(t.dates)), STRIKE_DAYS)
    assert np.allclose(strike[on], hour_shares(ATM_BANDS)) and not strike[~on].any()
    assert evening[on].sum(axis=1).tolist() == [6.0] * on.sum() and not evening[:, :18].any()
    assert np.allclose((strike + rest)[on], 1.0) and not rest[~on].any()
    assert rail[list(RAIL_DAYS)].all() and rail.sum() == 24 * len(RAIL_DAYS)
    # a rail strike on a day when ATM is on strike too is the ATM strike, not a second fact
    both = t.daily.assign(strike_rail=1)
    assert not strike_values(both, "rail")[on].any() and strike_values(both, "rail")[~on].all()
    # a calendar from before the strikes: no strike anywhere
    plain = t.daily.drop(columns=["strike_atm_hours", "strike_rail"])
    assert not any(strike_values(plain, k).any() for k in ("strike", "strike_evening", "strike_rest", "rail"))
    with pytest.raises(ValueError, match="unknown term"):
        strike_values(t.daily, "fog")


def test_the_terms_are_there_when_the_calendar_has_the_strike_hours():
    t, present = tables_with_strikes(metro_effect=0.5)
    assert default_terms(t) == DEFAULT_TERMS
    m = formula(t).fit(t, present)                                        # nobody asks for the terms
    assert m.time_terms == DEFAULT_TERMS and m.info["time_terms"] == list(DEFAULT_TERMS)
    assert m.time_names[-3:] == ["strike", "strike_evening", "rail"] and m.delta.shape == (1,)
    # a world model without the metro feature, or a calendar without the rail strikes, keeps the terms it can have
    before = t.z_names
    t.z_names = [n if n != "stops_metro" else "stops_tram" for n in t.z_names]
    assert default_terms(t) == ("strike", "strike_evening", "rail")
    t.z_names = before
    with_rail = t.daily
    t.daily = with_rail.drop(columns=["strike_rail"])
    assert default_terms(t) == ("strike", "strike_evening", "strike:stops_metro")
    t.daily = with_rail


def test_a_calendar_without_strike_hours_gives_the_formula_of_before():
    t, present = tables_with_strikes()
    plain_daily = t.daily.drop(columns=["strike_atm_hours", "strike_rail"])
    assert np.array_equal(time_design(t.daily)[0], time_design(plain_daily)[0])
    off = formula(t, ()).fit(t, present)                                  # the calendar has them, the formula not
    with_columns = t.daily
    t.daily = plain_daily
    assert default_terms(t) == ()
    before = formula(t).fit(t, present)                                   # an old clean folder, nothing asked
    t.daily = with_columns
    assert before.time_terms == () and before.delta is None and before.time_names == off.time_names
    assert np.array_equal(before.beta_t, off.beta_t) and np.array_equal(before.beta_c, off.beta_c)
    assert np.array_equal(before.log_rate(t), off.log_rate(t))
    t.daily = plain_daily
    with pytest.raises(ValueError, match="no strike columns"):
        formula(t, ("strike",)).fit(t, present)
    t.daily = with_columns


def test_strike_term_recovers_a_known_multiplier():
    t, present = tables_with_strikes()
    m = formula(t, ("strike",)).fit(t, present)
    assert m.time_names[-1] == "strike"
    assert np.exp(m.beta_t[-1]) == pytest.approx(2.0, rel=0.08)
    plain = formula(t, ()).fit(t, present)
    # a model without the term cannot see the strike hours: it misses about half of their rides
    strike = strike_values(t.daily, "strike") == 1
    seen = t.starts.sum(axis=2)[strike].sum()
    assert (present * np.exp(plain.log_rate(t))).sum(axis=2)[strike].sum() < 0.75 * seen
    assert (present * np.exp(m.log_rate(t))).sum(axis=2)[strike].sum() == pytest.approx(seen, rel=0.03)


def test_strike_by_cell_feature_puts_the_strike_rides_where_the_feature_is():
    t, present = tables_with_strikes(metro_effect=0.5)
    m = formula(t, ("strike", "strike:stops_metro")).fit(t, present)
    assert m.time_names[-1] == "strike" and len(m.beta_t) == len(formula(t, ("strike",)).fit(t, present).beta_t)
    assert m.delta.shape == (1,) and m.delta[0] == pytest.approx(0.5, abs=0.08)
    table = m.coefficients(t)
    assert table[table.block == "hour_term_x_cell"].term.tolist() == ["strike:stops_metro"]
    metro = t.z[:, t.z_names.index("stops_metro")]
    norm = m.seasonal_norm
    usual = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09"}], norm)))[0]
    strike = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09", "strike": True}], norm)))[0]
    ratio = strike / usual                                                    # [24, C]
    assert np.allclose(ratio[16], 1.0)                                        # a guaranteed hour: no change anywhere
    assert np.allclose(np.log(ratio[20]), m.beta_t[-1] + m.delta[0] * metro)  # a strike hour: more where the metro is
    assert ratio[20][metro > 1].min() > ratio[20][metro < -1].max()
    # another city's features: the pair uses that city's column
    other = t.z.copy()
    other[:, t.z_names.index("stops_metro")] = 0.0
    flat = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09", "strike": True}], norm), z=other))[0]
    flat_usual = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09"}], norm), z=other))[0]
    assert np.allclose(flat[20] / flat_usual[20], np.exp(m.beta_t[-1]))
    # a refit of this model (per-vehicle demand, cell effect) keeps its terms; a formula with one term has no pair
    assert m.like().time_terms == ("strike", "strike:stops_metro")
    assert formula(t, ("strike",)).fit(t, present).delta is None
    with pytest.raises(ValueError, match="not in the world model"):
        formula(t, ("strike:stops_funicular",)).fit(t, present)


def test_strike_key_of_a_day_spec_raises_the_strike_hours_only():
    t, present = tables_with_strikes()
    m = formula(t, ("strike",)).fit(t, present)
    norm = m.seasonal_norm
    usual = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09"}], norm)))[0].sum(axis=1)
    strike = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09", "strike": True}], norm)))[0].sum(axis=1)
    ratio = strike / usual
    k = np.exp(m.beta_t[-1])
    assert np.allclose(ratio[9:15], k) and np.allclose(ratio[18:], k)
    assert np.allclose(ratio[:8], 1.0) and np.allclose(ratio[15:18], 1.0)
    assert ratio[8] == pytest.approx(k ** 0.25)
    short = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09", "strike": "08:45-12:45"}], norm)))[0].sum(axis=1)
    assert np.allclose((short / usual)[13:], 1.0) and np.allclose((short / usual)[9:12], k)
    off = np.exp(m.log_rate(t, day_frame([{"date": "2026-10-09", "strike": False}], norm)))[0].sum(axis=1)
    assert np.allclose(off, usual)
    # the same key on a typical day (scenario_day)
    typical = np.exp(m.log_rate(t, scenario_day({"month": 10, "strike": True}, 4, 0)))[0].sum(axis=1)
    assert np.allclose(typical / np.exp(m.log_rate(t, scenario_day({"month": 10}, 4, 0)))[0].sum(axis=1), ratio)
    # a rail strike is another key, for a formula with the rail term
    rail = formula(t, ("strike", "rail")).fit(t, present)
    day = np.exp(rail.log_rate(t, day_frame([{"date": "2026-10-09", "rail_strike": True}], norm)))[0].sum(axis=1)
    base = np.exp(rail.log_rate(t, day_frame([{"date": "2026-10-09"}], norm)))[0].sum(axis=1)
    assert np.allclose(day / base, np.exp(rail.beta_t[-1]))


def test_real_dates_carry_their_strike_through_calendar_days_and_the_export():
    t, present = tables_with_strikes()
    fit = _fitted(t)
    fit.demand = formula(t).fit(t, present)
    first, last = str(t.dates[0]), str(t.dates[20])
    specs = calendar_days(fit, first, last)
    assert [i for i, s in enumerate(specs) if "strike" in s] == [4, 15] and specs[4]["strike"] == ATM_BANDS
    assert [i for i, s in enumerate(specs) if s.get("rail_strike")] == [9]
    frame = day_frame(specs, fit.demand.seasonal_norm)
    assert np.allclose(fit.demand.log_rate(t, frame), fit.demand.log_rate(t)[:21], atol=1e-3)
    # the export keeps the strike columns of the calendar, and the pickle brings them back
    supply = {"vehicles": np.ones((len(t.dates), 24, len(t.cells))), "dates": t.dates}
    lite = pickle.loads(pickle.dumps(export_formulas(fit, supply)))
    assert {"strike_atm_hours", "strike_rail"} <= set(lite.tables.daily.columns)
    assert calendar_days(lite, first, last) == specs
    # without the rail term the rail strike days do not travel; a formula without terms leaves the specs as they were
    fit.demand = formula(t, ("strike",)).fit(t, present)
    assert all("rail_strike" not in s for s in calendar_days(fit, first, last))
    fit.demand = formula(t, ()).fit(t, present)
    assert all("strike" not in s and "rail_strike" not in s for s in calendar_days(fit, first, last))


def test_day_spec_takes_the_strike_of_the_date_unless_the_spec_says_otherwise():
    t, present = tables_with_strikes()
    fit = _fitted(t)
    fit.demand = formula(t).fit(t, present)
    date = str(t.dates[4])
    assert day_spec(fit, {}, date)["strike"] == ATM_BANDS                # the strike that day had
    assert day_spec(fit, {"strike": False}, date)["strike"] is False     # the spec wins over the calendar
    assert day_spec(fit, {"strike": "08:45-12:45"}, date)["strike"] == "08:45-12:45"
    off = day_frame([day_spec(fit, {"strike": False}, date)], fit.demand.seasonal_norm)
    assert off["strike_atm_hours"].iloc[0] == ""
    assert "strike" not in day_spec(fit, {}, str(t.dates[5]))            # a day without a strike
    outside = day_spec(fit, {"strike": True}, "2027-03-05")              # a date after the observed calendar
    assert outside["strike"] is True and "strike" not in day_spec(fit, {}, "2027-03-05")


def test_a_strike_asked_of_a_model_without_the_term_is_refused():
    t, present = tables_with_strikes()
    fit = _fitted(t)
    fit.demand = formula(t, ()).fit(t, present)
    check_levers(fit, [{"month": 6}, {"date": "2026-06-05", "strike": False}])
    with pytest.raises(ValueError, match="without the strike terms"):
        check_levers(fit, [{"date": "2026-06-05", "strike": True}])
    fit.demand = formula(t).fit(t, present)
    check_levers(fit, [{"date": "2026-06-05", "strike": True}, {"date": "2026-06-08", "rail_strike": True}])
    fit.demand = formula(t, ("strike",)).fit(t, present)
    with pytest.raises(ValueError, match="no rail strike term"):
        check_levers(fit, [{"date": "2026-06-05", "rail_strike": True}])


def test_formulas_fitted_before_the_strikes_still_predict():
    t, present = tables_with_strikes()
    old = formula(t, ()).fit(t, present)
    expected = old.log_rate(t)
    for name in ("time_terms", "delta"):                                 # a pickle from before has neither field
        del old.__dict__[name]
    loaded = pickle.loads(pickle.dumps(old))
    assert loaded.time_terms is None and np.array_equal(loaded.log_rate(t), expected)
    # its refits stay without the terms, whatever the calendar now holds
    assert loaded.like().time_terms == () and loaded.like().fit(t, present).time_terms == ()
    fit = _fitted(t)
    fit.demand = loaded
    assert all("strike" not in s for s in calendar_days(fit, str(t.dates[0]), str(t.dates[20])))
    with pytest.raises(ValueError, match="without the strike terms"):
        check_levers(fit, [{"date": "2026-06-05", "strike": True}])
