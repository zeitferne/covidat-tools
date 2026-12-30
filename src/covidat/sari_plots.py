"""Plots and tables of SARI hospital admissions, see `sari` for the data."""

# ruff: noqa: PLR2004
from datetime import timedelta
from typing import Any, cast

import matplotlib.dates
import matplotlib.lines
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from . import cov
from .covdata import EstiInfo, add_sum_rows, calc_esti, sum_rows
from .deaths import SEASON_START_WEEK, add_season
from .deaths_plots import mark_newyear
from .sari import DIAGNOSES, NDAYS, definition_changes, last_report, limit_dates, stamp, standardize_by_age

DATASOURCE = "Statistische Daten des Dachverbandes der Sozialversicherungsträger"

_RANGE_LABEL = "Unsicherheitsbereich"  # Without 90%, as it is less for influenza, see TODO.md


def _diagnosis_label(diagnosis: str) -> str:
    return "Sonstige + Unbekannt" if diagnosis == "Sonstige" else diagnosis


def _diagnosis_color(diagnosis: str) -> str | None:
    return "grey" if diagnosis == "Sonstige" else None


def _stamp_place(fig: Figure, place: str, standstr: str) -> None:
    cov.stampit(fig, f"{DATASOURCE}, SARI-Daten nach {place}: {standstr}")


def plt_admissions(
    hist: pd.DataFrame,
    place: str,
    pltcol: str = "Aufnahmen",
    *,
    estimate: bool = False,
    splitcol: str = "Bundesland",
    showsum: bool = True,
    bigsum: bool = True,
) -> None:
    """Plot admissions per `splitcol`, and if `estimate` and `showsum`, their cumulative sum per season.

    If `bigsum`, also plot the estimates for the sum in detail.
    """
    standstr = stamp(hist)
    name = pltcol if pltcol == "Aufnahmen" else pltcol + "-Aufnahmen"
    icols = pltcol.split("+")
    if len(icols) > 1:
        hist = hist.copy()
        hist[pltcol] = hist[icols].sum(axis="columns")
    sari = hist.groupby([splitcol, "FileDate", "Datum"], sort=False).agg({pltcol: "sum"})
    sumname = "Österreich" if splitcol == "Bundesland" else "Gesamt"
    if showsum:
        sari = add_sum_rows(sari, splitcol, sumname, {pltcol: "sum"})
    # display(sari)
    _plt_admissions_grid(sari, place, pltcol, name, splitcol, estimate=estimate)

    if not estimate or not showsum:
        return

    sari_sum = cast(pd.DataFrame, sari.xs(sumname, level=splitcol))
    esti = calc_esti(sari_sum[pltcol], days=NDAYS, definition_changes=definition_changes(pltcol))
    if bigsum:
        _plt_sum_estimate(esti, place, pltcol, name, standstr)
        _plt_correction_factors(esti, place, name, standstr)
        _plt_growth(_calc_growth(esti), f"Österreich: Geschätzte SARI-{name}", standstr)
    _plt_seasons_cumulative(last_report(sari_sum)[pltcol].droplevel("FileDate"), esti, place, name, standstr)
    # display(sariat)


def _plt_admissions_grid(
    sari: pd.DataFrame, place: str, pltcol: str, name: str, splitcol: str, *, estimate: bool
) -> None:
    recent = limit_dates(sari)
    fdates = recent.index.unique("FileDate")
    fig, axs = cov.plt_mdiff(
        recent.xs(fdates[-1], level="FileDate", drop_level=False).reset_index(),
        recent.xs(fdates[-2], level="FileDate", drop_level=False).reset_index(),
        splitcol,
        vcol=pltcol,
        rwidth=1,
        ndays=NDAYS,
        logview=False,
        name=name.replace("-Aufnahmen", "-Aufn."),
        color="grey",
        sharey=False,
        weekly=True,
        multiday=False,
    )
    border = matplotlib.dates.date2num(sari.index.get_level_values("Datum")[-1]) - 7 * 2 - 3.5
    for ax, (_bl, sari0) in zip(axs.flat, sari.groupby(splitcol, sort=False), strict=False):
        if estimate:
            esti = calc_esti(sari0[pltcol], days=NDAYS, definition_changes=definition_changes(pltcol))
            newest = esti.newest.droplevel("i_age").iloc[: esti.esti_len]
            # display(pltcol, _bl, newest)
            ax.fill_between(newest.index, newest["low"], newest["high"], color="C0", alpha=0.15)
            ax.set_ylim(top=np.nanmax([ax.get_ylim()[1], newest["estimate"].max() * 1.03]))
        ax.axvspan(
            border, ax.get_xlim()[1], color="yellow", alpha=0.2, label="Offiziell unvollständiger Bereich", zorder=0
        )
        ax.axvline(border, color="k", ls="--", lw=1)
    fig.suptitle(f"SARI-Krankenhaus-{name} nach {place}", y=0.95)
    cov.stampit(fig, DATASOURCE)


def _plt_sum_estimate(esti: EstiInfo, place: str, pltcol: str, name: str, standstr: str) -> None:
    fig, ax = plt.subplots(layout="constrained")
    fig.suptitle(f"Österreich: Gemeldete & Geschätzte SARI-{name}")

    reports = esti.reports
    newest = esti.newest.droplevel("i_age").sort_index()
    ax.plot(newest["reported"], marker="o", label="Aktueller Stand (bisher gemeldet)")
    prev = reports.loc[reports["FileDate"] == reports["FileDate"].drop_duplicates().nlargest(2).iloc[-1], pltcol]
    ax.plot(prev.droplevel("i_age"), marker=".", ls="--", label="Vorheriger Stand", color="C0")

    newest = newest.tail(esti.esti_len)
    ax.fill_between(newest.index, newest["low"], newest["high"], color="C1", alpha=0.15, label=_RANGE_LABEL, zorder=1)
    ax.plot(newest["estimate"], color="C3", marker="s", label="Schätzung")

    ax.legend(loc="upper left")
    ax.set_ylim(bottom=0)
    ax.set_ylabel(name)
    # ax.set_xlim(*ax.get_xlim())
    ax.set_facecolor((0, 0, 0, 0))
    cov.set_date_opts(ax)
    _stamp_place(fig, place, standstr)


def _plt_correction_factors(esti: EstiInfo, place: str, name: str, standstr: str) -> None:
    fig, ax = plt.subplots(layout="constrained")
    # cov.set_logscale(ax)
    # cov.set_percent_opts(ax, decimals=3)
    fig.suptitle(f"Korrekturfaktor je Datenalter zu: Österreich: SARI-{name} (log)")
    ax.set_ylabel("Korrekturfaktor")
    ax.set_xlabel("Datenalter (Wochen bzw. Aktualisierungszyklen)")
    newest = esti.newest.droplevel("Datum").iloc[: esti.esti_len]
    # The range depends on the reported value, so it is only valid for the current ones
    ranges = newest[["low", "high"]].div(newest["reported"].where(newest["reported"] > 0), axis="index")
    ax.fill_between(
        ranges.index, ranges["low"], ranges["high"], alpha=0.3, color="C1", label=f"{_RANGE_LABEL} (aktuelle Werte)"
    )
    ax.plot(esti.factors["factor"].iloc[: esti.esti_len], marker="o", label="Korrekturfaktor")
    ax.legend()
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator("auto", integer=True))
    _stamp_place(fig, place, standstr)


def _calc_seasons(reported: pd.Series[float], esti: EstiInfo) -> pd.DataFrame:
    """Get the estimates of all weeks in `reported`, newest first, with the columns from `add_season`.

    Weeks before the first start of a season are omitted, as the sum of their season would be too low.
    """
    # `esti` only has the weeks of the last NDAYS, older ones are final
    newest = esti.newest["estimate"].droplevel("i_age")
    older = reported[~reported.index.isin(newest.index)]
    weeks = pd.concat([newest, older]).rename("estimate").rename_axis("date").sort_index(ascending=False).reset_index()
    weeks["is_prelim"] = weeks.index < _calc_n_prelim(esti)
    add_season(weeks)
    is_complete = weeks.groupby("jun_year")["jun_week"].transform("min") == SEASON_START_WEEK
    return cast(pd.DataFrame, weeks[is_complete])


def _plt_seasons_cumulative(reported: pd.Series[float], esti: EstiInfo, place: str, name: str, standstr: str) -> None:
    """Plot one line per season. `reported` are the values of the newest report by date."""
    weeks = _calc_seasons(reported, esti)
    fig, ax = plt.subplots(layout="constrained")
    n_seasons = weeks["jun_year"].nunique()
    # Oldest first, so that the newest season is in front. It always has the first color.
    for i, (year, season) in enumerate(weeks.groupby("jun_year")):
        _plt_estimated_line(
            ax,
            season.set_index("jun_1ydate"),
            int(season["is_prelim"].sum()),
            label=f"{year}/{(cast(int, year) + 1) % 100:02}",
            color=f"C{n_seasons - 1 - i}",
            cum=True,
            n_range=0,
        )
    ax.set_ylim(bottom=0)
    cov.set_date_opts(ax, showyear=False)
    if n_seasons:
        mark_newyear(ax, weeks, "jun_year", "jun_1ydate")
    ax.set_ylabel(f"{name} (kumulativ)")
    ax.legend(loc="upper left")
    fig.suptitle(f"Österreich: SARI-{name} kumulativ je Saison ab KW {SEASON_START_WEEK}, Schätzung")
    _stamp_place(fig, place, standstr)


def _calc_growth(esti: EstiInfo) -> pd.DataFrame:
    """Get the estimated growth compared to the previous week, and its range where values are not final yet.

    The range combines those of both weeks, assuming that their errors are independent.
    """
    newest = esti.newest[["low", "estimate", "high"]].where(esti.newest["reported"] > 0)
    logs = cast(pd.DataFrame, np.log(newest.droplevel("i_age").sort_index()))
    logs = logs.loc[: logs["estimate"].last_valid_index()]  # The newest may have no estimate
    growth = logs["estimate"].diff()
    up = logs["high"] - logs["estimate"]
    down = logs["estimate"] - logs["low"]
    is_new = logs.index.isin(esti.newest.index.get_level_values("Datum")[: esti.esti_len])
    log_growth = pd.DataFrame(
        {
            "low": (growth - np.hypot(down, up.shift())).where(is_new),
            "growth": growth,
            "high": (growth + np.hypot(up, down.shift())).where(is_new),
        }
    )
    return cast(pd.DataFrame, np.exp(log_growth))


def _doubling_time(g: float) -> float:
    return float(np.log(2) / np.log(g))


def _growth_to_y(growth: pd.Series[float]) -> pd.Series[float]:
    """Make growth and decline symmetric: x2 becomes 1, ÷2 becomes -1."""
    s = growth.copy()
    s[s < 1] = -(1 / s) + 1
    s[s >= 1] -= 1
    return s


def _fmt_growth_y(v: float, _pos: object = None) -> str:
    return f"×{v + 1:.2f}" if v >= 0 else f"÷{-v + 1:.2f}"


def _plt_growth(growth: pd.DataFrame, ttl: str, standstr: str) -> None:
    fig, ax = plt.subplots()
    color = sns.color_palette(n_colors=1)[0]

    change = _growth_to_y(growth["growth"])
    low = _growth_to_y(growth["low"])
    high = _growth_to_y(growth["high"])
    ax.axhline(0, color="k", lw=1, zorder=1)
    bar_args: dict[str, Any] = {
        "zorder": 2,
        "lw": 0,
        "aa": True,
        "snap": False,
        # alpha=0.3,
        "width": 5,
    }
    ax.bar(
        change.index,
        height=change.where(change < 0),
        color=color,
        edgecolor=color,
        label="Fallend",
        **bar_args,
    )
    ax.bar(
        change.index,
        height=change.where(change >= 0),
        color="C3",
        edgecolor="C3",
        label="Steigend",
        **bar_args,
    )
    ax.errorbar(
        change.index,
        change,
        yerr=[change - low, high - change],
        fmt="none",
        ecolor="k",
        elinewidth=1,
        capsize=2,
        label=_RANGE_LABEL,
        zorder=3,
    )
    valdates = change.loc[change.first_valid_index() :].index
    recent = change.iloc[int(-len(valdates) * 0.2) :]  # Always shown completely, except for outliers
    ax.set_ylim(
        top=min(
            3,
            np.nanmax(
                [min(ax.get_ylim()[1], 1.5), recent.quantile(0.99, interpolation="higher") * 1.05, high.iloc[-1]]
            ),
        ),
        bottom=max(
            -3,
            np.nanmin([max(ax.get_ylim()[0], -1.5), recent.quantile(0.01, interpolation="lower") * 1.05, low.iloc[-1]]),
        ),
    )

    last = change.iloc[-1]
    newest = growth.iloc[-1]
    ax.axhline(last, color="C0" if last < 0 else "C3", lw=1)
    ax.annotate(
        _fmt_growth_y(last)
        + f"\n= {newest['growth'] - 1:+.0%}".replace("-", "−")
        + (
            f"\nBereich: {_fmt_growth_y(low.iloc[-1])}\nbis {_fmt_growth_y(high.iloc[-1])}"
            if newest.notna().all()
            else ""
        )
        # Meaningless if it is not even clear that there is growth
        + (f"\n×2 in {_doubling_time(newest['growth']) * 7:.0f} T" if newest["low"] > 1 else ""),
        (change.index[-1], last),
        xytext=(10, 0),
        va="bottom",
        textcoords="offset points",
    )
    cov.set_date_opts(ax)
    ax.set_xlim(left=valdates[0], right=valdates[-1] + timedelta(6) + (valdates[-1] - valdates[0]) * 0.01)
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(f"{ttl}: Änderung gegenüber 7 Tage vorher", y=0.96)
    # ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"×{v:.1f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_growth_y))
    fig.autofmt_xdate()
    cov.stampit(fig, f"{DATASOURCE}, {standstr}")


def plt_by_age(
    report: pd.DataFrame,
    diag: str = "Aufnahmen",
    *,
    normalize: bool = True,
    extratitle: str = "",
    logscale: bool = False,
) -> None:
    """Plot admissions per age group for a single report by patient."""
    pdata = (
        limit_dates(report)
        .groupby(["Datum", "AgeFrom", "Bundesland"])
        .agg({"AnzEinwohner": "sum", diag: "sum", "Altersgruppe": "first"})
    )
    pdata = sum_rows(
        pdata, "Bundesland", "Österreich", {diag: "sum", "Altersgruppe": "first", "AnzEinwohner": "sum"}
    ).reset_index()
    # display(pdata)
    fig, ax = plt.subplots(layout="constrained")
    # fig.subplots_adjust(wspace=0.3, hspace=0.17)
    yname = diag
    if "Aufnahmen" not in diag:
        yname += "-Aufnahmen"
    if normalize:
        yname += " / 100.000 EW"
    pdata[yname] = pdata[diag]
    if normalize:
        pdata[yname] = pdata[yname] / pdata["AnzEinwohner"] * 100_000
    prelim_start = pdata["Datum"].max() - timedelta(21)
    # display(pdata)
    palette = sns.color_palette(n_colors=pdata["Altersgruppe"].nunique())
    lineargs: dict[str, Any] = {"x": "Datum", "y": yname, "hue": "Altersgruppe", "ax": ax, "palette": palette}
    # Both include the week of prelim_start, to connect the lines
    sns.lineplot(pdata.where(pdata["Datum"] >= prelim_start), marker="P", ls="--", legend=False, **lineargs)
    sns.lineplot(pdata.where(pdata["Datum"] <= prelim_start), marker="o", **lineargs)
    fig.legend(ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.98), loc="lower center")
    if legend := ax.get_legend():
        legend.remove()
    cov.set_date_opts(ax)
    fmt = matplotlib.ticker.ScalarFormatter(useOffset=False)
    fmt.set_scientific(False)
    ax.yaxis.set_major_formatter(fmt)
    # ax.set_title(selag)
    if logscale:
        cov.set_logscale(ax)
    else:
        ax.set_ylim(bottom=0)
    if not normalize:
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator("auto", integer=True))
    # ax.axvline(pdata["Datum"].max() - timedelta(14), color="k")
    ax.set_xlim(left=pdata["Datum"].min())

    # axs.flat[-1].set_xlabel("Kalenderwoche ab")
    fig.suptitle(f"Österreich: SARI-Krankenhaus-{yname} je Altersgruppe{extratitle}, {stamp(report)}", y=1.1)
    cov.stampit(fig, DATASOURCE)
    cov.labelend2(ax, pdata, yname, "Altersgruppe", shorten=lambda n: n, colorize=palette)


def display_tables(hist: pd.DataFrame) -> None:
    for cname in ("COVID", "Aufnahmen"):
        display(
            hist.assign(Stand=pd.DatetimeIndex(hist.index.get_level_values("FileDate")).strftime("%y-%m-%d"))
            .loc[
                lambda df: df.index.get_level_values("FileDate") >= df.index.get_level_values("FileDate").unique()[-15]
            ]
            .groupby(["Datum", "Stand"])[[cname]]
            .sum()
            .reset_index()
            .pivot(index="Datum", columns="Stand")
            .droplevel(0, axis=1)
            .tail(60)
            .pipe(lambda df: df.rename(columns={c: c[3:] for c in df.columns}, errors="raise"))
            .style.format(precision=0, na_rep="-")
            .format_index(formatter=lambda dt: dt.strftime("%d.%m %yW%V"))
            .set_caption(cname)
        )


def plt_by_diagnosis(
    hist: pd.DataFrame,
    state: str | None = None,
    *,
    log: bool = False,
    cum: bool = False,
    include_others: bool = True,
) -> None:
    sariat = hist
    if state:
        sariat = cast(pd.DataFrame, sariat.xs(state, level="Bundesland"))
    diags = [d for d in DIAGNOSES if include_others or d != "Sonstige"]
    sariat = sariat[diags].groupby(["FileDate", "Datum"]).sum()
    ttl = f"{state or 'Österreich'}: SARI-Krankenhaus-Aufnahmen je Diagnose"
    _plt_estimated_lines(sariat, ttl, stamp(hist), {d: definition_changes(d) for d in diags}, log=log, cum=cum)


def plt_by_state(
    hist: pd.DataFrame,
    population: pd.Series[float],
    diagnosis: str | None = None,
    *,
    log: bool = False,
    cum: bool = False,
) -> None:
    """`population` must be daily and have the index levels BundeslandID, Bundesland and Datum."""
    col = diagnosis or "Aufnahmen"  # Not the sum of the diagnoses, as patients can have more than one
    sariat = hist.groupby(["Bundesland", "FileDate", "Datum"])[col].sum().unstack("Bundesland")
    ttl = f"{diagnosis + '-' if diagnosis else ''}SARI-Krankenhaus-Aufnahmen je Bundesland"
    changes = dict.fromkeys(sariat.columns, definition_changes(col))
    _plt_estimated_lines(sariat, ttl, stamp(hist), changes, log=log, cum=cum, population=population, unit=" / 100k EW")


def plt_by_state_standardized(
    by_patient: pd.DataFrame, diagnosis: str | None = None, *, log: bool = False, cum: bool = False
) -> None:
    """Like `plt_by_state`, but age-standardized, and by residence, as age is only known in the data by patient."""
    col = diagnosis or "Aufnahmen"
    rates = standardize_by_age(by_patient, col)
    _plt_estimated_lines(
        rates,
        f"Altersstandardisierte {diagnosis + '-' if diagnosis else ''}SARI-Krankenhaus-Aufnahmen je Bundesland",
        stamp(by_patient),
        dict.fromkeys(rates.columns, definition_changes(col)),
        log=log,
        cum=cum,
        unit=" / 100k EW",
        source=f"{DATASOURCE}, SARI-Daten nach Wohnort, standardisiert mit Europäischer Standardbevölkerung 2013",
    )


def _plt_estimated_lines(
    sariat: pd.DataFrame,
    ttl: str,
    standstr: str,
    changes: dict[str, list[pd.Timestamp]],
    *,
    log: bool,
    cum: bool,
    population: pd.Series[float] | None = None,
    unit: str = "",
    source: str = DATASOURCE,
) -> None:
    """Plot one line per column. If `population` is given, the columns must be states.

    `changes` are the `definition_changes` of each column. `unit` must be given if the lines do not show counts. There
    is no range then.
    """
    fig, ax = plt.subplots(layout="constrained")
    if log:
        cov.set_logscale(ax)
    ymax = 10.0
    for cname in sariat.columns:
        # print(f"{cname=}")
        esti = calc_esti(sariat[cname], days=NDAYS, definition_changes=changes[cname])
        newest = esti.newest
        if population is not None:
            bev = population.xs(cname, level="Bundesland").droplevel("BundeslandID")
            newest = newest.mul(
                100_000 / newest.join(bev.rename("AnzEinwohner"), on="Datum")["AnzEinwohner"], axis="index"
            )
        # display(newest)
        line_ymax = _plt_estimated_line(
            ax,
            newest.droplevel("i_age"),
            _calc_n_prelim(esti),
            label=_diagnosis_label(cname),
            color=_diagnosis_color(cname),
            cum=cum,
            n_range=esti.esti_len if not cum and not unit else 0,
        )
        ymax = max(ymax, line_ymax)
    ax.set_ylim(bottom=0.9 if log else 0, top=ymax * (1.5 if log else 1.05))
    ax.set_xlim(left=limit_dates(sariat).index.get_level_values("Datum").min())
    cov.set_date_opts(ax)
    ax.set_ylabel(("Krankenhaus-Aufnahmen (kumulativ)" if cum else "Neuaufnahmen / Woche") + unit)
    scalestr = " (logarithmisch)" if log else ""
    fig.suptitle(f"{ttl}{scalestr}, {standstr}, Schätzung")
    ax.legend(frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1))
    cov.stampit(fig, source)


def _calc_n_prelim(esti: EstiInfo) -> int:
    """Number of newest weeks that are expected to still change considerably."""
    factor = esti.factors["factor"]
    return max((int(age) + 1 for age in factor.index[(factor >= 1.05) | factor.isna()]), default=0)


def _plt_estimated_line(
    ax: Axes,
    newest: pd.DataFrame,
    n_prelim: int,
    *,
    label: str,
    color: str | None,
    cum: bool,
    n_range: int,
) -> float:
    """Plot the estimates from `EstiInfo.newest`, but with dates as index. Returns the highest value.

    The line is dashed for the newest `n_prelim` weeks, and the range is shown for `n_range`.
    """
    estimate = newest["estimate"]
    if cum:
        estimate = estimate[::-1].cumsum(skipna=False)[::-1]
    lines = ax.plot(estimate.iloc[n_prelim:], label=label, marker="o", color=color)
    cl = lines[0].get_color()
    # Includes the newest reliable week, to connect the lines
    ax.plot(estimate.iloc[: n_prelim + 1], ls="--", color=cl, marker=".")
    if n_range:
        ranges = newest.iloc[:n_range]
        ax.fill_between(ranges.index, ranges["low"], ranges["high"], alpha=0.2, color=cl)
    return float(np.nan_to_num(estimate.max()))


def _plt_by_report_date_ax(ax: Axes, hist: pd.DataFrame, **pltargs: Any) -> None:
    sariat = hist[DIAGNOSES].groupby(["FileDate"]).sum().diff()

    for diagname in sariat.columns:
        ax.plot(
            sariat[diagname],
            label=_diagnosis_label(diagname),
            color=_diagnosis_color(diagname),
            **pltargs,
        )


def plt_by_report_date(by_hospital: pd.DataFrame, by_patient: pd.DataFrame) -> None:
    fig, ax = plt.subplots()
    fig.suptitle(
        f"Österreich: SARI-Krankenhaus-Aufnahmen nach Meldedatum je Diagnose, {stamp(by_hospital)}",
        y=0.93,
    )

    hist = limit_dates(by_hospital, "FileDate")
    _plt_by_report_date_ax(ax, hist, marker="o")

    khline = matplotlib.lines.Line2D([], [], color="k", marker="o", label="Daten nach KH")
    patline = matplotlib.lines.Line2D(
        [], [], color="k", marker="D", markersize=3, ls="--", label="Daten nach PatientIn"
    )
    ax.legend(
        handles=[khline, patline]
        + [matplotlib.lines.Line2D([], [], color=h.get_color(), label=h.get_label()) for h in ax.get_lines()]
    )

    ax.set_prop_cycle(None)
    _plt_by_report_date_ax(ax, by_patient, lw=1, marker="D", markersize=3, ls="--")

    cov.stampit(fig, DATASOURCE)
    cov.set_date_opts(ax)
    ax.set_ylabel("Nach+Neumeldungen / Woche")
    ax.set_xlabel("Meldedatum")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=hist.index.get_level_values("FileDate").min())
