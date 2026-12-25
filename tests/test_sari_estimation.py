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
from covidat.covdata import EstiInfo, calc_esti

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
FINALS_SMALL = pd.Series(10, index=WEEKS)  # Too small for `change_compl`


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

    for stat in ("min", "median", "max"):
        assert esti.change_compl[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)
        assert esti.change_agg_cum[stat].tolist() == pytest.approx(TRUE_FACTORS)
    for stat in ("median", "max"):
        assert esti.change_agg_inner_cum[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


@pytest.mark.xfail(strict=True, reason="Reports without enough older weeks have incomplete products")
def test_short_reports_do_not_change_fallback_range() -> None:
    esti = calc_esti(make_reports(FINALS))

    assert esti.change_agg_inner_cum["min"].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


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

    assert esti.change_compl.loc[0, ["min", "median", "max"]].tolist() == pytest.approx([100 / 50, 100 / 40, 100 / 30])
    assert esti.change_compl.loc[1, ["min", "median", "max"]].tolist() == pytest.approx([100 / 70] * 3)


def test_skipped_reports_do_not_change_main_factors() -> None:
    esti = calc_esti(make_reports(FINALS, skip=(20, 21, 22)))

    for stat in ("min", "median", "max"):
        assert esti.change_compl[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)


@pytest.mark.xfail(strict=True, reason="The change of several weeks is used as that of one")
def test_skipped_reports_do_not_change_weekly_factors() -> None:
    regular = calc_esti(make_reports(FINALS))
    esti = calc_esti(make_reports(FINALS, skip=(20, 21, 22)))

    assert esti.change_agg["max"].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(
        regular.change_agg["max"].loc[:MAX_ESTI_AGE].tolist()
    )


@pytest.mark.xfail(strict=True, reason="Division by 0")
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
    for stat in ("min", "max"):
        assert esti.change_compl[stat].loc[:MAX_ESTI_AGE].tolist() == pytest.approx(TRUE_FACTORS)
        assert esti.change_agg_cum[stat].tolist() == pytest.approx(TRUE_FACTORS)


def test_definition_changes_of_sums() -> None:
    assert sari.definition_changes("Aufnahmen") == []
    assert sari.definition_changes("COVID+Influenza") == sari.definition_changes("Influenza")
    assert len(sari.definition_changes("Sonstige")) == 2


def test_small_values_only_have_fallback_factors() -> None:
    esti = calc_esti(make_reports(FINALS_SMALL))

    assert esti.change_compl.empty
    assert esti.change_agg_cum["median"].tolist() == pytest.approx(TRUE_FACTORS)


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
