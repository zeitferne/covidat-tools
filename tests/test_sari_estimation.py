"""Tests of the SARI estimation with synthetic reports, for which the correct result is known.

Tests marked as `xfail` show known bugs, see TODO.md. Remove the mark when fixing them.
"""

from collections.abc import Callable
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
RANGE = ["q05", "median", "q95"]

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
    for stat in ("min", "median", "max"):
        assert esti.change_agg_cum[stat].tolist() == pytest.approx(TRUE_FACTORS)
    for stat in ("median", "q95"):
        assert esti.change_agg_inner_cum[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


@pytest.mark.xfail(strict=True, reason="Reports without enough older weeks have incomplete products")
def test_short_reports_do_not_change_fallback_range() -> None:
    esti = calc_esti(make_reports(FINALS))

    assert esti.change_agg_inner_cum["q05"].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


def test_estimates_final_values() -> None:
    estimate = newest_estimate(calc_esti(make_reports(FINALS)))

    assert estimate.index.equals(WEEKS[-MAX_ESTI_AGE:])
    assert estimate.tolist() == pytest.approx(FINALS[estimate.index].tolist())


def test_range_and_median_of_varying_completeness() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        """Vary what is known in the first report of a week: 30%, 40% or 50%."""
        is_first = fdate.tz_localize(None) - week < timedelta(14)
        return value + (WEEKS.get_loc(week) % 3 - 1) * 10 if is_first else value

    esti = calc_esti(make_reports(pd.Series(100, index=WEEKS), adjust=adjust))

    assert esti.change_compl.loc[0, RANGE].tolist() == pytest.approx([100 / 50, 100 / 40, 100 / 30])
    assert esti.change_compl.loc[1, RANGE].tolist() == pytest.approx([100 / 70] * 3)


def test_single_unusual_report_does_not_change_range() -> None:
    def adjust(fdate: pd.Timestamp, week: pd.Timestamp, value: int) -> int:
        return value // 4 if week == WEEKS[10] and fdate.tz_localize(None) - week < timedelta(14) else value

    esti = calc_esti(make_reports(FINALS, adjust=adjust))

    assert esti.change_compl.loc[0, RANGE].tolist() == pytest.approx([TRUE_FACTORS[0]] * 3)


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


def test_report_after_holiday_without_comparable_ones_uses_all() -> None:
    reports = make_reports(LONG_FINALS["2025-06-09":], adjust=know_less_after_holiday)

    esti = calc_esti(reports)

    assert esti.change_compl.loc[0, "median"] == pytest.approx(TRUE_FACTORS[0])
    assert esti.change_compl.loc[0, "count"] > 30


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


@pytest.mark.xfail(strict=True, reason="The change of several weeks is used as that of one")
def test_skipped_reports_do_not_change_weekly_factors() -> None:
    regular = calc_esti(make_reports(FINALS))
    esti = calc_esti(make_reports(FINALS, skip=(20, 21, 22)))

    assert esti.change_agg["max"].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(
        regular.change_agg["max"].loc[:MAX_ESTI_AGE].tolist()
    )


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
    for stat in ("min", "max"):
        assert esti.change_agg_cum[stat].tolist() == pytest.approx(TRUE_FACTORS)


def test_definition_changes_of_sums() -> None:
    assert sari.definition_changes("Aufnahmen") == []
    assert sari.definition_changes("COVID+Influenza") == sari.definition_changes("Influenza")
    assert len(sari.definition_changes("Sonstige")) == 2


def test_small_values_only_have_fallback_factors() -> None:
    esti = calc_esti(make_reports(FINALS_SMALL))

    assert esti.change_compl.empty
    assert esti.change_agg_cum["median"].tolist() == pytest.approx(TRUE_FACTORS)


def test_no_admissions_have_no_factors() -> None:
    esti = calc_esti(make_reports(pd.Series(0, index=WEEKS)))

    assert esti.change_compl.empty
    assert esti.change_agg_inner_cum.empty


# --- Lines


@pytest.mark.xfail(strict=True, reason="Returns the highest unreliable age, which is one less")
def test_number_of_preliminary_weeks() -> None:
    assert sari_plots._calc_n_prelim(calc_esti(make_reports(FINALS))) == N_INCOMPLETE


@pytest.mark.xfail(strict=True, reason="Follows from the wrong number of preliminary weeks")
def test_solid_line_has_only_reliable_weeks() -> None:
    ax, _ymax = plot_line(make_reports(FINALS))

    # The first point of the solid line may be preliminary, to connect it with the dashed line
    assert line_data(ax, "-").index[1:].max() <= WEEKS[-1 - N_INCOMPLETE]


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


@pytest.mark.xfail(strict=True, reason="One week is counted twice")
def test_cumulative_fallback_line_ends_at_total() -> None:
    ax, _ymax = plot_line(make_reports(FINALS_SMALL), cum=True)

    assert line_data(ax, ":").iloc[0] == pytest.approx(FINALS_SMALL.sum())


@pytest.mark.xfail(strict=True, reason="Adds up the diagnoses instead of using `Aufnahmen`")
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
