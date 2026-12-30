"""Tests of the SARI estimation with synthetic reports, for which the correct result is known.

Tests marked as `xfail` show known bugs, see TODO.md. Remove the mark when fixing them.
"""

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes

from covidat import sari, sari_plots
from covidat.covdata import EstiInfo, _estimate_final, calc_esti, count_workdays_before_report
from covidat.workdays import AustrianHolidays

N_WEEKS = 40
FIRST_WEEK = pd.Timestamp("2026-01-05")  # The reports include the start and end of daylight saving time
REPORT_DELAY = timedelta(days=8, hours=7)  # From Monday of the newest week to the report on Tuesday
MAX_ESTI_AGE = 10

# Share of the final value that is known by age in weeks. Complete afterwards.
COMPLETENESS = [0.4, 0.7, 0.8, 0.9]
TRUE_FACTORS = [1 / c for c in COMPLETENESS] + [1.0] * (MAX_ESTI_AGE + 1 - len(COMPLETENESS))
N_INCOMPLETE = len(COMPLETENESS)

WEEKS = pd.date_range(FIRST_WEEK, periods=N_WEEKS, freq="7D")

# All are multiples of 100, so that the reported values are integers
FINALS = pd.Series([100 * (2 + i % 5) for i in range(N_WEEKS)], index=WEEKS)
FINALS_SMALL = pd.Series(10, index=WEEKS)


# Weekly reports for more than two years, the last one after Whit Monday
LONG_WEEKS = pd.date_range("2024-01-01", "2026-05-18", freq="7D")
LONG_FINALS = pd.Series(100, index=LONG_WEEKS)
AFTER_HOLIDAY = pd.to_datetime(
    [
        *("2024-04-02", "2024-05-21"),
        *("2025-01-07", "2025-04-22", "2025-06-10", "2025-12-09"),
        *("2026-04-07", "2026-05-26"),
    ]
)


def make_reports(
    finals: pd.Series,
    *,
    name: str = "Aufnahmen",
    skip: tuple[int, ...] = (),
    delay: timedelta = REPORT_DELAY,
    adjust: Callable[[pd.Timestamp, pd.Timestamp, int], int] = lambda _fdate, _week, value: value,
) -> pd.Series:
    """Create one report per week in `finals`, except for the indexes in `skip`."""
    rows = {}
    for i_report, newest in enumerate(finals.index):
        if i_report in skip:
            continue
        fdate = (newest + delay).tz_localize("UTC")
        for age, week in enumerate(finals.index[i_report::-1]):
            share = COMPLETENESS[age] if age < N_INCOMPLETE else 1
            rows[fdate, week] = adjust(fdate, week, round(finals[week] * share))
    return pd.Series(rows, name=name).rename_axis(["FileDate", "Datum"]).sort_index()


def newest_estimate(esti: EstiInfo) -> pd.Series:
    """Get the estimates of the newest weeks."""
    return esti.newest["estimate"].droplevel("i_age").sort_index().tail(esti.esti_len)


def plot_line(reports: pd.Series, *, cum: bool = False) -> tuple[Axes, float]:
    esti = calc_esti(reports)
    _fig, ax = plt.subplots()
    ymax = sari_plots._plt_estimated_line(
        ax,
        esti.newest.droplevel("i_age"),
        sari_plots._calc_n_prelim(esti),
        label="x",
        color=None,
        cum=cum,
        n_range=0 if cum else esti.esti_len,
    )
    return ax, ymax


def line_data(ax: Axes, linestyle: str) -> pd.Series:
    """Get the values of the line with this style, newest first."""
    (line,) = [ln for ln in ax.get_lines() if ln.get_linestyle() == linestyle]
    return pd.Series(np.asarray(line.get_ydata()), index=pd.DatetimeIndex(np.asarray(line.get_xdata())))


# --- calc_esti


@pytest.mark.parametrize("extra_days", [0, 1, 2], ids=["Tuesday", "Wednesday", "Thursday"])
@pytest.mark.parametrize("finals", [FINALS, FINALS_SMALL], ids=["large", "small"])
def test_recovers_true_factors(finals: pd.Series, extra_days: int) -> None:
    esti = calc_esti(make_reports(finals, delay=REPORT_DELAY + timedelta(extra_days)))

    assert esti.factors["factor"].tolist() == pytest.approx(TRUE_FACTORS)
    assert esti.factors["spread"].tolist() == [0] * len(TRUE_FACTORS)  # Less than expected by chance


def test_estimates_final_values() -> None:
    estimate = newest_estimate(calc_esti(make_reports(FINALS)))

    assert estimate.index.equals(WEEKS[-MAX_ESTI_AGE:])
    assert estimate.tolist() == pytest.approx(FINALS[estimate.index].tolist())


def vary_completeness(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
    """Vary what is known in the first report of a week: 30%, 40% or 50%."""
    is_first = fdate.tz_localize(None) - week < timedelta(14)
    return value + (WEEKS.get_loc(week) % 3 - 1) * (value // 4) if is_first else value


def test_spread_of_varying_completeness() -> None:
    rng = np.random.default_rng(1)
    share = pd.Series(0.4 * np.exp(rng.normal(0, 0.1, len(LONG_WEEKS))), index=LONG_WEEKS)

    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        return round(100_000 * share[week]) if fdate.tz_localize(None) - week < timedelta(14) else value

    factors = calc_esti(make_reports(pd.Series(100_000, index=LONG_WEEKS[:-1]), adjust=adjust)).factors

    assert factors.loc[0, "factor"] == pytest.approx(1 / 0.4, rel=0.03)
    assert factors.loc[0, "spread"] == pytest.approx(0.1, rel=0.15)
    assert factors["spread"].iloc[1:].tolist() == [0] * MAX_ESTI_AGE


@pytest.mark.parametrize("expected_final", [1, 5, 30, 1000])
@pytest.mark.parametrize("spread", [0, 0.1])
def test_range_contains_final_values(expected_final: int, spread: float) -> None:
    rng = np.random.default_rng(1)
    n = 5000
    final = rng.poisson(rng.uniform(0.5, 1.5, n) * expected_final)
    share = np.clip(0.45 * np.exp(rng.normal(0, spread, n)), 0, 1)
    reported = pd.Series(rng.binomial(final, share), index=pd.Index([0] * n, name="i_age"), dtype=float)

    result = _estimate_final(reported, pd.DataFrame({"factor": [1 / 0.45], "spread": [spread]}))

    in_range = ((final >= result["low"]) & (final <= result["high"])).mean()
    assert in_range > 0.88
    # Small values have no range of whole numbers with exactly 90%, so it is more
    if expected_final >= 1000:
        assert in_range < 0.92


def test_range_is_relatively_wider_for_small_values() -> None:
    small, large = (calc_esti(make_reports(finals)).newest.iloc[0] for finals in (FINALS_SMALL, FINALS))

    assert small["high"] / small["low"] > 1.5 * large["high"] / large["low"]


def test_range_allows_for_missing_values_if_none_are_reported() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        return 0 if fdate.tz_localize(None) - week < timedelta(14) and week == WEEKS[-1] else value

    newest = calc_esti(make_reports(FINALS_SMALL, adjust=adjust)).newest.iloc[0]

    assert newest["reported"] == newest["estimate"] == newest["low"] == 0
    assert newest["high"] > 0


def test_range_is_wider_with_few_reports() -> None:
    def spread(n_weeks: int) -> float:
        reports = make_reports(pd.Series(100_000, index=WEEKS[:n_weeks]), adjust=vary_completeness)
        return float(calc_esti(reports).factors.loc[0, "spread"])

    # Multiples of 3 weeks, so that completeness varies equally
    assert spread(15) > 1.2 * spread(18)
    assert spread(18) > 1.2 * spread(N_WEEKS)


def test_single_unusual_report_has_limited_influence() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        return value // 2 if week == WEEKS[10] and fdate.tz_localize(None) - week < timedelta(14) else value

    esti = calc_esti(make_reports(FINALS, adjust=adjust))

    assert esti.factors.loc[0, "factor"] == pytest.approx(TRUE_FACTORS[0], rel=0.02)
    assert esti.factors.loc[0, "spread"] < 0.1  # The unusual one is twice as high


def know_less_after_holiday(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
    """Halve what is known about the newest week if there was no working day before the report."""
    fdate = fdate.tz_localize(None)
    return value // 2 if fdate - week < timedelta(14) and fdate.normalize() in AFTER_HOLIDAY else value


def test_report_after_holiday_uses_only_such_reports() -> None:
    esti = calc_esti(make_reports(LONG_FINALS, adjust=know_less_after_holiday), days=380)

    assert esti.factors["factor"].tolist() == pytest.approx([TRUE_FACTORS[0] * 2, *TRUE_FACTORS[1:]])
    assert newest_estimate(esti).tolist() == pytest.approx([100] * MAX_ESTI_AGE)


@pytest.mark.parametrize("final", [10, 100])
def test_usual_report_ignores_those_after_holiday(final: int) -> None:
    finals = pd.Series(final, index=LONG_WEEKS[:-1])

    esti = calc_esti(make_reports(finals, adjust=know_less_after_holiday), days=380)

    assert esti.factors["factor"].tolist() == pytest.approx(TRUE_FACTORS)
    assert newest_estimate(esti).tolist() == pytest.approx([final] * MAX_ESTI_AGE)


def test_report_after_holiday_without_comparable_ones_has_no_estimate() -> None:
    # The only comparable reports are from 2025-12-09 and 2026-04-07
    esti = calc_esti(make_reports(LONG_FINALS["2025-06-09":], adjust=know_less_after_holiday))

    assert esti.factors["factor"].iloc[:2].isna().all()
    assert esti.factors["factor"].iloc[2:].tolist() == pytest.approx(TRUE_FACTORS[2:])
    assert esti.newest[["low", "estimate", "high"]].iloc[:2].isna().all(axis=None)
    assert esti.newest.iloc[2:].notna().all(axis=None)


def test_includes_late_additions_to_few_weeks() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        """Report only 80% for every third week, until it is complete at an age of 6 weeks."""
        is_late = WEEKS.get_loc(week) % 3 == 0 and fdate.tz_localize(None) - week < timedelta(7 * 7)
        return value * 4 // 5 if is_late else value

    esti = calc_esti(make_reports(pd.Series(100, index=WEEKS), adjust=adjust))

    # 12 of the 34 weeks that were reported at an age of 6 weeks
    late_factor = 34 / (34 - 12 * 0.2)
    expected = [f * late_factor if age < 6 else f for age, f in enumerate(TRUE_FACTORS)]
    assert esti.factors["factor"].tolist() == pytest.approx(expected)


def test_includes_additions_after_ten_weeks() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        return value * 9 // 10 if fdate.tz_localize(None) - week < timedelta(7 * 15) else value

    esti = calc_esti(make_reports(pd.Series(1000, index=WEEKS), adjust=adjust))

    assert esti.factors["factor"].tolist() == pytest.approx([f / 0.9 for f in TRUE_FACTORS])


def test_includes_weeks_first_reported_as_zero() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        """Report the newest week only every second time."""
        return 0 if fdate.tz_localize(None) - week < timedelta(14) and WEEKS.get_loc(week) % 2 else value

    esti = calc_esti(make_reports(FINALS_SMALL[:-1], adjust=adjust))

    # The reports after Easter Monday and Whit Monday are ignored
    is_known = [i % 2 == 0 for i, week in enumerate(WEEKS[:-2]) if week + timedelta(8) not in AFTER_HOLIDAY]
    expected = TRUE_FACTORS[0] * len(is_known) / sum(is_known)
    assert esti.factors.loc[0, "factor"] == pytest.approx(expected)


def test_too_few_reports_have_no_estimate() -> None:
    esti = calc_esti(make_reports(FINALS[:MAX_ESTI_AGE]))

    assert esti.factors["factor"].isna().all()
    assert esti.newest["estimate"].isna().all()


def test_days_limit_returned_weeks() -> None:
    reports = make_reports(LONG_FINALS)

    esti = calc_esti(reports, days=380)

    expected = sari.limit_dates(reports.to_frame(), days=380).index.unique("Datum")
    assert esti.reports.index.unique("Datum").sort_values().equals(expected.sort_values())


@pytest.mark.parametrize(
    ("newest_week", "report", "expected"),
    [
        ("2026-11-16", "2026-11-24", 1),  # Usual Tuesday
        ("2026-11-16", "2026-11-25", 2),
        ("2025-12-01", "2025-12-09", 0),  # 8 December on Monday
        ("2026-11-30", "2026-12-09", 1),  # 8 December on Tuesday
        ("2026-03-30", "2026-04-07", 0),  # Easter Monday
        ("2026-05-18", "2026-05-26", 0),  # Whit Monday
        ("2025-12-22", "2026-01-02", 3),  # New Year's Day
    ],
)
def test_workdays_before_report(newest_week: str, report: str, expected: int) -> None:
    # Shortly after midnight in Austria, but still the day before in UTC
    fdate = pd.Timestamp(report + " 00:30", tz="Europe/Vienna").tz_convert("UTC")

    workdays = count_workdays_before_report(pd.DatetimeIndex([fdate]), pd.DatetimeIndex([newest_week]))

    assert workdays.tolist() == [expected]


def test_number_of_holidays() -> None:
    holidays = AustrianHolidays().holidays("2026-01-01", "2026-12-31")

    assert len(holidays) == 13
    assert pd.Timestamp("2026-05-14") in holidays  # Ascension Day
    assert pd.Timestamp("2026-06-04") in holidays  # Corpus Christi


@pytest.mark.parametrize(
    ("newest_week", "extra_days", "message"),
    [
        ("2026-05-04", 0, None),
        ("2026-05-11", 0, "(Christi Himmelfahrt am 14.05.): Schätzungen für diese Woche"),  # Thursday
        ("2026-04-27", 0, "Staatsfeiertag am 01.05."),  # Friday
        ("2025-01-06", 0, None),  # Holiday on Monday of the newest week
        ("2026-05-18", 0, "sehr unsicher"),  # Tuesday after Whit Monday
        ("2026-05-18", 1, "evtl. ungenauer"),  # One working day, but Wednesday
        ("2026-05-04", 1, "etwas zu hoch"),
        ("2026-05-11", 1, "etwas zu hoch"),  # Only one warning, even with a holiday
    ],
)
def test_warning_about_report_date(
    newest_week: str, extra_days: int, message: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    reports = make_reports(LONG_FINALS[:newest_week], delay=REPORT_DELAY + timedelta(extra_days))

    sari.warn_on_unusual_report_date(reports.to_frame())

    if message is None:
        assert not caplog.records
    else:
        (record,) = caplog.records
        assert message in record.getMessage()


def test_skipped_reports_do_not_change_factors() -> None:
    esti = calc_esti(make_reports(FINALS, skip=(20, 21, 22)))

    assert esti.factors["factor"].tolist() == pytest.approx(TRUE_FACTORS)


def test_changed_definition_of_influenza() -> None:
    (changed,) = sari.definition_changes("Influenza")

    def adjust(fdate: pd.Timestamp, _week: pd.Timestamp, value: int) -> int:
        return value if fdate >= changed else value * 4 // 5

    reports = make_reports(FINALS, name="Influenza", adjust=adjust)
    assert (reports.index.unique("FileDate") < changed).sum() > MAX_ESTI_AGE
    assert (reports.index.unique("FileDate") >= changed).sum() > MAX_ESTI_AGE

    esti = calc_esti(reports, definition_changes=[changed])

    estimate = newest_estimate(esti)
    assert estimate.tolist() == pytest.approx(FINALS[estimate.index].tolist())
    assert esti.factors["factor"].tolist() == pytest.approx(TRUE_FACTORS)


def test_definition_changes_of_sums() -> None:
    assert sari.definition_changes("Aufnahmen") == []
    assert sari.definition_changes("COVID+Influenza") == sari.definition_changes("Influenza")
    assert len(sari.definition_changes("Sonstige")) == 2


def test_no_admissions_have_no_factors() -> None:
    esti = calc_esti(make_reports(pd.Series(0, index=WEEKS)))

    assert esti.factors["factor"].isna().all()


# --- Lines


def test_number_of_preliminary_weeks() -> None:
    assert sari_plots._calc_n_prelim(calc_esti(make_reports(FINALS))) == N_INCOMPLETE


def test_solid_line_has_only_reliable_weeks() -> None:
    ax, _ymax = plot_line(make_reports(FINALS))

    # Both include the newest reliable week, to connect them
    assert line_data(ax, "-").index.max() == WEEKS[-1 - N_INCOMPLETE]
    assert line_data(ax, "--").index.min() == WEEKS[-1 - N_INCOMPLETE]


@pytest.mark.parametrize("cum", [False, True])
@pytest.mark.parametrize("finals", [FINALS, FINALS_SMALL], ids=["large", "small"])
def test_line_shows_final_values(finals: pd.Series, cum: bool) -> None:  # noqa: FBT001
    ax, ymax = plot_line(make_reports(finals), cum=cum)

    solid = line_data(ax, "-")
    dashed = line_data(ax, "--")
    assert solid.index.union(dashed.index).equals(WEEKS)
    expected = finals.cumsum() if cum else finals
    for line in (solid, dashed):
        assert line.tolist() == pytest.approx(expected[line.index].tolist())
    assert ymax == pytest.approx(expected.max())


@pytest.mark.parametrize("cum", [False, True])
def test_weeks_without_factors_are_not_shown(cum: bool) -> None:  # noqa: FBT001
    reports = make_reports(LONG_FINALS["2025-06-09":], adjust=know_less_after_holiday)

    ax, ymax = plot_line(reports, cum=cum)

    for style in ("-", "--"):
        line = line_data(ax, style)
        is_unknown = line.index >= LONG_WEEKS[-2]
        assert line[is_unknown].isna().all()
        assert line[~is_unknown].notna().all()
    n_known = len(reports.index.unique("Datum")) - 2
    assert ymax == pytest.approx(100 * n_known if cum else 100)


def test_detailed_plots_without_factors_for_newest_weeks() -> None:
    reports = make_reports(LONG_FINALS["2025-06-09":], adjust=know_less_after_holiday)
    hist = reports.to_frame().assign(Bundesland="Wien").set_index("Bundesland", append=True)

    sari_plots.plt_admissions(hist, "Ort", estimate=True)

    _grid, estimate_fig, _factors, growth_fig, _seasons = (plt.figure(n) for n in plt.get_fignums())
    (line,) = [ln for ln in estimate_fig.axes[0].get_lines() if ln.get_label() == "Schätzung"]
    estimate = pd.Series(np.asarray(line.get_ydata()), index=pd.DatetimeIndex(np.asarray(line.get_xdata())))
    assert estimate[: LONG_WEEKS[-3]].tolist() == pytest.approx([100] * len(estimate[: LONG_WEEKS[-3]]))
    assert estimate[LONG_WEEKS[-2] :].isna().all()
    assert "nan" not in growth_fig.axes[0].texts[0].get_text()


@pytest.mark.parametrize("days", [None, 100], ids=["all", "older weeks not estimated"])
def test_cumulative_sum_starts_with_each_season(days: int | None) -> None:
    # Starts after week 21 of 2023, and the newest season only has one week
    finals = pd.Series(100, index=pd.date_range("2023-06-05", "2026-05-18", freq="7D"))
    reports = make_reports(finals, delay=REPORT_DELAY + timedelta(1))
    reported = reports.xs(reports.index.get_level_values("FileDate").max(), level="FileDate")

    sari_plots._plt_seasons_cumulative(reported, calc_esti(reports, days=days), "", "", "")

    ax = plt.gca()
    seasons = {
        ln.get_label(): (ln, dashed)
        for ln, dashed in zip(ax.get_lines()[:-1:2], ax.get_lines()[1:-1:2], strict=True)  # Last: New year
    }
    assert list(seasons) == ["2024/25", "2025/26", "2026/27"]
    for label, n_weeks, n_dashed in [("2024/25", 52, 0), ("2025/26", 52, N_INCOMPLETE - 1), ("2026/27", 1, 1)]:
        solid, dashed = seasons[label]
        assert len(solid.get_ydata()) == n_weeks - n_dashed
        values = np.union1d(solid.get_ydata(), dashed.get_ydata())
        assert values.tolist() == pytest.approx([100 * (i + 1) for i in range(n_weeks)])


def test_growth_of_final_values() -> None:
    esti = calc_esti(make_reports(FINALS))

    growth = sari_plots._calc_growth(esti)

    assert growth["growth"].iloc[1:].tolist() == pytest.approx((FINALS / FINALS.shift()).iloc[1:].tolist())
    assert growth["low"].notna().sum() == growth["high"].notna().sum() == esti.esti_len


def test_growth_range_combines_both_weeks() -> None:
    esti = calc_esti(make_reports(FINALS))
    estimate = esti.newest["estimate"]
    newest = esti.newest.assign(low=estimate / np.exp(0.3), high=estimate * np.exp(0.4))

    growth = sari_plots._calc_growth(replace(esti, newest=newest)).iloc[-1]

    # Errors of 0.3 and 0.4 in opposite directions
    assert np.log(growth["high"] / growth["growth"]) == pytest.approx(0.5)
    assert np.log(growth["growth"] / growth["low"]) == pytest.approx(0.5)


@pytest.mark.parametrize(("low", "is_shown"), [(1.1, True), (0.9, False)])
def test_doubling_time_is_only_shown_for_clear_growth(low: float, is_shown: bool) -> None:  # noqa: FBT001
    growth = pd.DataFrame({"low": low, "growth": 1.2, "high": 1.5}, index=WEEKS)

    sari_plots._plt_growth(growth, "", "")

    (text,) = plt.gca().texts
    assert ("×2 in 27 T" in text.get_text()) == is_shown


def test_admissions_by_state_count_patients_once() -> None:
    reports = make_reports(FINALS)
    # Everyone has both COVID and influenza
    hist = pd.DataFrame(
        {
            "Aufnahmen": reports,
            "COVID": reports,
            "Influenza": reports,
            "RSV": 0,
            "Pneumokokken": 0,
            "Sonstige": 0,
        }
    )
    hist = hist.assign(Bundesland="Wien", Station="N").set_index(["Bundesland", "Station"], append=True)
    days = pd.date_range(WEEKS[0], WEEKS[-1])
    population = pd.Series(
        100_000,
        index=pd.MultiIndex.from_product([[9], ["Wien"], days], names=["BundeslandID", "Bundesland", "Datum"]),
        name="AnzEinwohner",
    )

    sari_plots.plt_by_state(hist, population)

    solid = line_data(plt.gca(), "-")
    assert solid.tolist() == pytest.approx(FINALS[solid.index].tolist())


def test_age_standardized_rates_do_not_depend_on_age_structure() -> None:
    reports = make_reports(FINALS).to_frame()
    newest = reports.index.get_level_values("FileDate").max()
    ages = {0: 1, 5: 2, 15: 3, 30: 4, 45: 5, 60: 6, 70: 7, 80: 8}
    parts = []
    for state, factors in {"Tirol": ages, "Wien": dict.fromkeys(ages, 1)}.items():
        for (age, share), sex in product(ages.items(), ["M", "W"]):
            # Both states have the same rates per age, but Tirol has more old inhabitants
            size = factors[age]
            part = reports.mul(share * size).assign(Bundesland=state, AgeFrom=age, Geschlecht=sex)
            # Update of the population, only in the newest report
            is_newest = part.index.get_level_values("FileDate") == newest
            parts.append(part.assign(AnzEinwohner=np.where(is_newest, 100_000, 90_000) * size))
    by_patient = pd.concat(parts).set_index(["Bundesland", "AgeFrom", "Geschlecht"], append=True).sort_index()

    rates = sari.standardize_by_age(by_patient, "Aufnahmen")

    # Mean of the shares above, weighted with the standard population
    mean_share = (5 * 1 + 11 * 2 + 17.5 * 3 + 20.5 * 4 + 20.5 * 5 + 11.5 * 6 + 9 * 7 + 5 * 8) / 100
    for state in ("Tirol", "Wien"):
        esti = calc_esti(rates[state])
        assert esti.factors["factor"].tolist() == pytest.approx(TRUE_FACTORS)
        assert newest_estimate(esti).tolist() == pytest.approx((FINALS[-MAX_ESTI_AGE:] * mean_share).tolist())

    sari_plots.plt_by_state_standardized(by_patient)

    assert [text.get_text() for text in plt.gca().get_legend().get_texts()] == ["Tirol", "Wien"]
