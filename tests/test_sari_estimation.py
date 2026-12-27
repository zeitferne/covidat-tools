"""Tests of the SARI estimation with synthetic reports, for which the correct result is known.

Tests marked as `xfail` show known bugs, see TODO.md. Remove the mark when fixing them.
"""

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes

from covidat import sari, sari_plots
from covidat.covdata import EstiInfo, calc_esti, count_workdays_before_report
from covidat.workdays import AustrianHolidays

N_WEEKS = 40
FIRST_WEEK = pd.Timestamp("2026-01-05")  # The reports include the start and end of daylight saving time
REPORT_DELAY = timedelta(days=8, hours=7)  # From Monday of the newest week to the report on Tuesday
MAX_ESTI_AGE = 10
RANGE = ["low", "median", "high"]

# Share of the final value that is known by age in weeks. Complete afterwards.
COMPLETENESS = [0.4, 0.7, 0.8, 0.9]
TRUE_FACTORS = [1 / c for c in COMPLETENESS] + [1.0] * (MAX_ESTI_AGE + 1 - len(COMPLETENESS))
N_INCOMPLETE = len(COMPLETENESS)

WEEKS = pd.date_range(FIRST_WEEK, periods=N_WEEKS, freq="7D")

# All are multiples of 100, so that the reported values are integers
FINALS = pd.Series([100 * (2 + i % 5) for i in range(N_WEEKS)], index=WEEKS)
FINALS_SMALL = pd.Series(10, index=WEEKS)  # Too small for `change_compl`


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


def newest_estimate(esti: EstiInfo, name: str = "Aufnahmen") -> pd.Series:
    """Get the estimates of the newest weeks. There are none for the oldest, as they have too few reports."""
    last = sari_plots._last_values(esti, name)
    return (last * esti.change_compl["median"]).droplevel("i_age").sort_index().tail(esti.esti_len)


def plot_line(reports: pd.Series, *, cum: bool = False) -> tuple[Axes, float]:
    esti = calc_esti(reports)
    _fig, ax = plt.subplots()
    last = sari_plots._last_values(esti, str(reports.name))
    ymax = sari_plots._plt_estimated_line(ax, last, esti, label="x", color=None, cum=cum, show_range=not cum)
    return ax, ymax


def line_data(ax: Axes, linestyle: str) -> pd.Series:
    """Get the values of the line with this style, newest first."""
    (line,) = [ln for ln in ax.get_lines() if ln.get_linestyle() == linestyle]
    return pd.Series(np.asarray(line.get_ydata()), index=pd.DatetimeIndex(np.asarray(line.get_xdata())))


# --- calc_esti


@pytest.mark.parametrize("extra_days", [0, 1, 2], ids=["Tuesday", "Wednesday", "Thursday"])
def test_recovers_true_factors(extra_days: int) -> None:
    esti = calc_esti(make_reports(FINALS, delay=REPORT_DELAY + timedelta(extra_days)))

    for stat in RANGE:
        assert esti.change_compl[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)
    assert esti.change_agg_cum.tolist() == pytest.approx(TRUE_FACTORS)
    for stat in ("median", "high"):
        assert esti.change_agg_inner_cum[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


def test_short_reports_do_not_change_fallback_range() -> None:
    esti = calc_esti(make_reports(FINALS))

    assert esti.change_agg_inner_cum["low"].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


def test_estimates_final_values() -> None:
    estimate = newest_estimate(calc_esti(make_reports(FINALS)))

    assert estimate.index.equals(WEEKS[-MAX_ESTI_AGE:])
    assert estimate.tolist() == pytest.approx(FINALS[estimate.index].tolist())


def vary_completeness(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
    """Vary what is known in the first report of a week: 30%, 40% or 50%."""
    is_first = fdate.tz_localize(None) - week < timedelta(14)
    return value + (WEEKS.get_loc(week) % 3 - 1) * 10 if is_first else value


def test_range_and_median_of_varying_completeness() -> None:
    esti = calc_esti(make_reports(pd.Series(100, index=WEEKS), adjust=vary_completeness))

    # Without the reports after Easter Monday and Whit Monday
    known = [
        30 + i % 3 * 10 for i, week in enumerate(WEEKS[:-MAX_ESTI_AGE]) if week + timedelta(8) not in AFTER_HOLIDAY
    ]
    assert len(known) == esti.change_compl.loc[0, "count"] == 28
    logs = np.log(100 / np.array(known))
    margin = 1.7033 * logs.std(ddof=1) * np.sqrt(1 + 1 / 28)  # t distribution with 27 degrees of freedom
    expected = [np.exp(logs.mean() - margin), 100 / 40, np.exp(logs.mean() + margin)]
    assert esti.change_compl.loc[0, RANGE].tolist() == pytest.approx(expected, rel=1e-4)
    assert esti.change_compl.loc[1, RANGE].tolist() == pytest.approx([100 / 70] * 3)


def test_range_is_wider_with_few_reports() -> None:
    def width(n_weeks: int) -> float:
        factors = calc_esti(make_reports(pd.Series(100, index=WEEKS[:n_weeks]), adjust=vary_completeness)).change_compl
        return float(np.log(factors.loc[0, "high"] / factors.loc[0, "low"]))

    # 4, 6 and 28 comparable reports
    assert width(14) > 1.2 * width(17)
    assert width(17) > 1.2 * width(N_WEEKS)


def test_single_unusual_report_has_limited_influence_on_range() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        return value // 2 if week == WEEKS[10] and fdate.tz_localize(None) - week < timedelta(14) else value

    esti = calc_esti(make_reports(FINALS, adjust=adjust))

    assert esti.change_compl.loc[0, "median"] == pytest.approx(TRUE_FACTORS[0])
    assert esti.change_compl.loc[0, "high"] < 1.3 * TRUE_FACTORS[0]  # The unusual one is twice as high


def know_less_after_holiday(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
    """Halve what is known about the newest week if there was no working day before the report."""
    fdate = fdate.tz_localize(None)
    return value // 2 if fdate - week < timedelta(14) and fdate.normalize() in AFTER_HOLIDAY else value


def test_report_after_holiday_uses_only_such_reports() -> None:
    esti = calc_esti(make_reports(LONG_FINALS, adjust=know_less_after_holiday), days=380)

    assert esti.change_compl.loc[0, RANGE].tolist() == pytest.approx([TRUE_FACTORS[0] * 2] * 3)
    # Reports until 2026-03-10 are old enough
    assert esti.change_compl.loc[0, "count"] == 6
    assert esti.change_compl["median"].loc[1:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS[1:])
    assert newest_estimate(esti).tolist() == pytest.approx([100] * MAX_ESTI_AGE)


def test_usual_report_ignores_those_after_holiday() -> None:
    esti = calc_esti(make_reports(LONG_FINALS[:-1], adjust=know_less_after_holiday), days=380)

    assert esti.change_compl.loc[0, RANGE].tolist() == pytest.approx([TRUE_FACTORS[0]] * 3)
    assert newest_estimate(esti).tolist() == pytest.approx([100] * MAX_ESTI_AGE)


def test_report_after_holiday_without_comparable_ones_has_no_estimate() -> None:
    # The only comparable report is from 2025-12-09, others are too new
    esti = calc_esti(make_reports(LONG_FINALS["2025-06-09":], adjust=know_less_after_holiday))

    for factors in (esti.change_compl["median"], esti.change_agg_cum, esti.change_agg_inner_cum["median"]):
        assert factors.index.min() == 2
        assert factors.loc[2:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS[2:])


def test_fallback_ignores_reports_after_holiday() -> None:
    finals = pd.Series(10, index=LONG_WEEKS[:-1])
    reports = make_reports(finals, adjust=know_less_after_holiday)

    esti = calc_esti(reports, days=380)

    assert esti.change_compl.empty
    assert esti.change_agg_cum.tolist() == pytest.approx(TRUE_FACTORS)
    for stat in RANGE:
        assert esti.change_agg_inner_cum[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


def test_fallback_includes_late_additions_to_few_weeks() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        """Report only 80% for every third week, until it is complete at an age of 6 weeks."""
        is_late = WEEKS.get_loc(week) % 3 == 0 and fdate.tz_localize(None) - week < timedelta(7 * 7)
        return value * 4 // 5 if is_late else value

    esti = calc_esti(make_reports(pd.Series(100, index=WEEKS), adjust=adjust))

    late_factor = 1.25 ** (12 / 34)  # 12 of the 34 weeks that were reported at an age of 6 weeks
    expected = [f * late_factor if age < 6 else f for age, f in enumerate(TRUE_FACTORS)]
    assert esti.change_agg_cum.tolist() == pytest.approx(expected)


def test_too_few_changes_have_no_fallback_factors() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        """Only report the newest week at once for two of the weeks."""
        return 0 if fdate.tz_localize(None) - week < timedelta(14) and week not in WEEKS[20:22] else value

    esti = calc_esti(make_reports(FINALS_SMALL, adjust=adjust))

    assert esti.change_agg_cum.index.min() == 1
    assert esti.change_agg_inner_cum.index.min() == 1


def test_days_limit_returned_weeks() -> None:
    reports = make_reports(LONG_FINALS)

    esti = calc_esti(reports, days=380)

    expected = sari.limit_dates(reports.to_frame(), days=380).index.unique("Datum")
    assert esti.change_single.index.unique("Datum").sort_values().equals(expected.sort_values())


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
        ("2026-05-11", 0, None),
        ("2026-05-18", 0, "sehr unsicher"),  # Tuesday after Whit Monday
        ("2026-05-18", 1, "evtl. ungenauer"),  # One working day, but Wednesday
        ("2026-05-11", 1, "etwas zu hoch"),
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


def test_skipped_reports_do_not_change_main_factors() -> None:
    esti = calc_esti(make_reports(FINALS, skip=(20, 21, 22)))

    for stat in RANGE:
        assert esti.change_compl[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


def test_skipped_reports_do_not_change_fallback_factors() -> None:
    esti = calc_esti(make_reports(FINALS, skip=(20, 21, 22)))

    assert esti.change_agg_cum.tolist() == pytest.approx(TRUE_FACTORS)
    for stat in RANGE:
        assert esti.change_agg_inner_cum[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


def test_first_reported_as_zero() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        return 0 if week == WEEKS[10] and fdate.tz_localize(None) - week < timedelta(14) else value

    esti = calc_esti(make_reports(FINALS, adjust=adjust))

    assert np.isfinite(esti.change_compl).all(axis=None)


def test_changed_definition_of_influenza() -> None:
    (changed,) = sari.definition_changes("Influenza")

    def adjust(fdate: pd.Timestamp, _week: pd.Timestamp, value: int) -> int:
        return value if fdate >= changed else value * 4 // 5

    reports = make_reports(FINALS, name="Influenza", adjust=adjust)
    assert (reports.index.unique("FileDate") < changed).sum() > MAX_ESTI_AGE
    assert (reports.index.unique("FileDate") >= changed).sum() > MAX_ESTI_AGE

    esti = calc_esti(reports, definition_changes=[changed])

    estimate = newest_estimate(esti, "Influenza")
    assert estimate.tolist() == pytest.approx(FINALS[estimate.index].tolist())
    for stat in RANGE:
        assert esti.change_compl[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)
    assert esti.change_agg_cum.tolist() == pytest.approx(TRUE_FACTORS)


def test_definition_changes_of_sums() -> None:
    assert sari.definition_changes("Aufnahmen") == []
    assert sari.definition_changes("COVID+Influenza") == sari.definition_changes("Influenza")
    assert len(sari.definition_changes("Sonstige")) == 2


def test_small_values_only_have_fallback_factors() -> None:
    esti = calc_esti(make_reports(FINALS_SMALL))

    assert esti.change_compl.empty
    assert esti.change_agg_cum.tolist() == pytest.approx(TRUE_FACTORS)


def test_no_admissions_have_no_factors() -> None:
    esti = calc_esti(make_reports(pd.Series(0, index=WEEKS)))

    assert esti.change_compl.empty
    assert esti.change_agg_inner_cum.empty


# --- Lines


def test_number_of_preliminary_weeks() -> None:
    assert sari_plots._calc_n_prelim(calc_esti(make_reports(FINALS))) == N_INCOMPLETE


def test_solid_line_has_only_reliable_weeks() -> None:
    ax, _ymax = plot_line(make_reports(FINALS))

    # Both include the newest reliable week, to connect them
    assert line_data(ax, "-").index.max() == WEEKS[-1 - N_INCOMPLETE]
    assert line_data(ax, "--").index.min() == WEEKS[-1 - N_INCOMPLETE]


@pytest.mark.parametrize("cum", [False, True])
def test_line_shows_final_values(cum: bool) -> None:  # noqa: FBT001
    ax, ymax = plot_line(make_reports(FINALS), cum=cum)

    solid = line_data(ax, "-")
    dashed = line_data(ax, "--")
    assert solid.index.union(dashed.index).equals(WEEKS)
    expected = FINALS.cumsum() if cum else FINALS
    for line in (solid, dashed):
        assert line.tolist() == pytest.approx(expected[line.index].tolist())
    assert ymax == pytest.approx(expected.max())


def test_fallback_line_shows_final_values() -> None:
    ax, _ymax = plot_line(make_reports(FINALS_SMALL))

    fallback = line_data(ax, ":")
    assert fallback.index[0] == WEEKS[-1]
    assert fallback.tolist() == pytest.approx(FINALS_SMALL[fallback.index].tolist())


def test_cumulative_fallback_line_ends_at_total() -> None:
    ax, _ymax = plot_line(make_reports(FINALS_SMALL), cum=True)

    assert line_data(ax, ":").iloc[0] == pytest.approx(FINALS_SMALL.sum())


@pytest.mark.parametrize("cum", [False, True])
def test_weeks_without_factors_are_not_shown(cum: bool) -> None:  # noqa: FBT001
    reports = make_reports(LONG_FINALS["2025-06-09":], adjust=know_less_after_holiday)

    ax, ymax = plot_line(reports, cum=cum)

    for style in ("-", "--", ":"):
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

    _grid, estimate_fig, _factors, growth_fig = (plt.figure(n) for n in plt.get_fignums())
    (line,) = [ln for ln in estimate_fig.axes[0].get_lines() if ln.get_label() == "Schätzung mit Medianquote"]
    estimate = pd.Series(np.asarray(line.get_ydata()), index=pd.DatetimeIndex(np.asarray(line.get_xdata())))
    assert estimate[: LONG_WEEKS[-3]].tolist() == pytest.approx([100] * len(estimate[: LONG_WEEKS[-3]]))
    assert estimate[LONG_WEEKS[-2] :].isna().all()
    assert "nan" not in growth_fig.axes[0].texts[0].get_text()


def test_growth_of_varying_completeness() -> None:
    esti = calc_esti(make_reports(pd.Series(100, index=WEEKS), adjust=vary_completeness))

    growth = sari_plots._calc_growth(sari_plots._last_values(esti, "Aufnahmen"), esti)

    # Only the newest week varies, so its range is the same as that of the estimate, but relative to the previous week
    newest = sari_plots._last_values(esti, "Aufnahmen").xs(0, level="i_age").iloc[0]
    factors = esti.change_compl.loc[0]
    assert growth["growth"].iloc[-1] == pytest.approx(newest * factors["median"] / 100)
    assert growth["low"].iloc[-1] == pytest.approx(newest * factors["low"] / 100)
    assert growth["high"].iloc[-1] == pytest.approx(newest * factors["high"] / 100)
    assert growth["growth"].iloc[1:-1].tolist() == pytest.approx([1] * (N_WEEKS - 2))
    assert growth["low"].notna().sum() == growth["high"].notna().sum() == esti.esti_len


def test_growth_range_combines_both_weeks() -> None:
    esti = calc_esti(make_reports(FINALS))
    factors = esti.change_compl.assign(
        low=lambda df: df["median"] / np.exp(0.3), high=lambda df: df["median"] * np.exp(0.4)
    )
    esti = replace(esti, change_compl=factors)

    newest = sari_plots._calc_growth(sari_plots._last_values(esti, "Aufnahmen"), esti).iloc[-1]

    # Errors of 0.3 and 0.4 in opposite directions
    assert np.log(newest["high"] / newest["growth"]) == pytest.approx(0.5)
    assert np.log(newest["growth"] / newest["low"]) == pytest.approx(0.5)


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
