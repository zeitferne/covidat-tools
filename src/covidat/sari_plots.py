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

from . import cov
from .covdata import EstiInfo, add_sum_rows, calc_esti, sum_rows
from .sari import DIAGNOSES, NDAYS, definition_changes, limit_dates, stamp

DATASOURCE = "Statistische Daten des Dachverbandes der Sozialversicherungsträger"

_RANGE_LABEL = "90-%-Prognoseintervall"


def _diagnosis_label(diagnosis: str) -> str:
    return "Sonstige + Unbekannt" if diagnosis == "Sonstige" else diagnosis


def _diagnosis_color(diagnosis: str) -> str | None:
    return "grey" if diagnosis == "Sonstige" else None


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
    """Plot admissions per `splitcol`, and if `bigsum`, estimates for their sum in detail."""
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

    if not estimate or not showsum or not bigsum:
        return

    esti = calc_esti(
        sari.xs(sumname, level=splitcol)[pltcol],
        days=NDAYS,
        definition_changes=definition_changes(pltcol),
    )
    _plt_sum_estimate(esti, place, pltcol, name, standstr)
    _plt_correction_factors(esti, place, name)
    last = _last_values(esti, pltcol)
    _plt_growth(_calc_growth(last, esti), f"Österreich: Geschätzte SARI-{name}", standstr)
    # display(sariat)


def _last_values(esti: EstiInfo, col: str) -> pd.Series[float]:
    single = esti.change_single
    return cast("pd.Series[float]", single.loc[single["FileDate"] == single["FileDate"].max(), col])


def _apply_factors(last: pd.Series[float], factors: pd.Series[float], esti: EstiInfo) -> pd.Series[float]:
    """Correct the values. Old weeks without a factor are regarded as final, new ones become nan."""
    ages = last.index.get_level_values("i_age")
    by_age = factors.reindex(ages)
    return last * by_age.where(by_age.notna() | (ages <= esti.esti_len), 1).to_numpy()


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
            last = _last_values(esti, pltcol).iloc[: esti.esti_len]
            # display(pltcol, _bl, last, esti.change_agg_inner_cum)
            ax.fill_between(
                last.index.get_level_values("Datum"),
                last * esti.change_compl["low"],
                last * esti.change_compl["high"],
                color="C0",
                alpha=0.15,
            )
            ax.set_ylim(top=max(ax.get_ylim()[1], (last * esti.change_compl["median"]).max() * 1.03))
        ax.axvspan(
            border, ax.get_xlim()[1], color="yellow", alpha=0.2, label="Offiziell unvollständiger Bereich", zorder=0
        )
        ax.axvline(border, color="k", ls="--", lw=1)
    fig.suptitle(f"SARI-Krankenhaus-{name} nach {place}", y=0.95)
    cov.stampit(fig, DATASOURCE)


def _plt_sum_estimate(esti: EstiInfo, place: str, pltcol: str, name: str, standstr: str) -> None:
    fig, ax = plt.subplots(layout="constrained")
    fig.suptitle(f"Österreich: Gemeldete & Geschätzte SARI-{name} (aus Daten nach {place})")

    sariat = esti.change_single
    last = _last_values(esti, pltcol)
    ax.plot(last.reset_index("i_age", drop=True), marker="o", label="Aktueller Stand (bisher gemeldet)")
    prev = sariat.loc[sariat["FileDate"] == sariat["FileDate"].unique()[-2], pltcol]
    ax.plot(prev.reset_index("i_age", drop=True), marker=".", ls="--", label="Vorheriger Stand", color="C0")

    ax.fill_between(
        last.index.get_level_values("Datum"),
        (last * esti.change_compl["low"]).reset_index("i_age", drop=True),
        (last * esti.change_compl["high"]).reset_index("i_age", drop=True),
        color="C1",
        alpha=0.15,
        label=_RANGE_LABEL,
        zorder=1,
    )

    esti_med = (last * esti.change_compl["median"]).reset_index("i_age", drop=True).sort_index().tail(esti.esti_len)
    ax.plot(
        esti_med,
        color="C3",
        marker="s",
        label="Schätzung mit Medianquote",
    )
    # display(esti_med)

    ax.legend(loc="upper left")
    ax.set_ylim(bottom=0)
    ax.set_ylabel(name)
    # ax.set_xlim(*ax.get_xlim())
    ax.set_facecolor((0, 0, 0, 0))
    cov.set_date_opts(ax)
    cov.stampit(fig, f"{DATASOURCE}, SARI: {standstr}")


def _plt_correction_factors(esti: EstiInfo, place: str, name: str) -> None:
    # display(esti.change_single)
    fig, ax = plt.subplots(layout="constrained")
    # cov.set_logscale(ax)
    # cov.set_percent_opts(ax, decimals=3)
    fig.suptitle(f"Korrekturfaktor je Datenalter zu: Österreich: SARI-{name} (aus Daten nach {place}) (log)")
    ax.set_ylabel("Korrekturfaktor")
    ax.set_xlabel("Datenalter (Wochen bzw. Aktualisierungszyklen)")
    cc = esti.change_compl.head(10)
    i_age = cc.index.get_level_values("i_age")
    ax.fill_between(i_age, cc["low"], cc["high"], alpha=0.3, color="C1", label=_RANGE_LABEL)
    ax.plot(i_age, cc["median"], marker="o", label="Median")
    ax.legend()
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator("auto", integer=True))
    # display(esti.change_compl.style.set_caption(pltcol))


def _calc_growth(last: pd.Series[float], esti: EstiInfo) -> pd.DataFrame:
    """Get the estimated growth compared to the previous week, and its range where values are not final yet.

    The range combines those of both weeks, assuming that their errors are independent.
    """
    known = last.where(last > 0)
    estimates = pd.DataFrame(
        {stat: _apply_factors(known, esti.change_compl[stat], esti) for stat in ("low", "median", "high")}
    )
    logs = cast(pd.DataFrame, np.log(estimates.droplevel("i_age").sort_index()))
    logs = logs.loc[: logs["median"].last_valid_index()]  # The newest may have no estimate
    growth = logs["median"].diff()
    up = logs["high"] - logs["median"]
    down = logs["median"] - logs["low"]
    is_new = logs.index.isin(last.index.get_level_values("Datum")[: esti.esti_len])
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
        + (f"\n90 %: {_fmt_growth_y(low.iloc[-1])}\nbis {_fmt_growth_y(high.iloc[-1])}" if newest.notna().all() else "")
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
    _plt_estimated_lines(sariat, ttl, stamp(hist), changes, log=log, cum=cum, population=population)


def _plt_estimated_lines(
    sariat: pd.DataFrame,
    ttl: str,
    standstr: str,
    changes: dict[str, list[pd.Timestamp]],
    *,
    log: bool,
    cum: bool,
    population: pd.Series[float] | None = None,
) -> None:
    """Plot one line per column. If `population` is given, the columns must be states.

    `changes` are the `definition_changes` of each column.
    """
    fig, ax = plt.subplots(layout="constrained")
    if log:
        cov.set_logscale(ax)
    ymax = 10.0
    for cname in sariat.columns:
        # print(f"{cname=}")
        esti = calc_esti(sariat[cname], days=NDAYS, definition_changes=changes[cname])
        last = _last_values(esti, cname)
        if population is not None:
            bev = population.xs(cname, level="Bundesland").droplevel("BundeslandID")
            last = last * 100_000 / last.to_frame().merge(bev, on="Datum", how="left")["AnzEinwohner"]
        # display(last)
        line_ymax = _plt_estimated_line(
            ax,
            last,
            esti,
            label=_diagnosis_label(cname),
            color=_diagnosis_color(cname),
            cum=cum,
            show_range=not cum and population is None,
        )
        ymax = max(ymax, line_ymax)
    ax.set_ylim(bottom=0.9 if log else 0, top=ymax * (1.5 if log else 1.05))
    ax.set_xlim(left=limit_dates(sariat).index.get_level_values("Datum").min())
    cov.set_date_opts(ax)
    ax.set_ylabel(
        ("Krankenhaus-Aufnahmen (kumulativ)" if cum else "Neuaufnahmen / Woche")
        + (" / 100k EW" if population is not None else "")
    )
    scalestr = " (logarithmisch)" if log else ""
    fig.suptitle(f"{ttl}{scalestr}, {standstr}, Schätzung")
    ax.legend(frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1))
    cov.stampit(fig, DATASOURCE)


def _calc_n_prelim(esti: EstiInfo) -> int:
    """Number of newest weeks that are expected to still change considerably."""

    def n_unreliable(change: pd.Series[float]) -> float:
        return float(change[(change >= 1.05) | ~np.isfinite(change)].index.get_level_values("i_age").max()) + 1

    compl = esti.change_compl["median"]
    maxprelim = 10.0 if compl.empty else n_unreliable(compl)
    prelim = n_unreliable(compl.combine_first(esti.change_agg_cum))
    if not np.isfinite(maxprelim):
        maxprelim = 10
    if not np.isfinite(prelim):
        prelim = 7
    if prelim < 3:
        prelim = maxprelim
    return int(prelim)


def _plt_estimated_line(
    ax: Axes,
    last: pd.Series[float],
    esti: EstiInfo,
    *,
    label: str,
    color: str | None,
    cum: bool,
    show_range: bool,
) -> float:
    """Plot the newest report `last` with corrections from `esti`. Returns the highest value."""
    xs = last.index.get_level_values("Datum")
    change_compl = esti.change_compl
    change_compl.loc[
        ~np.isfinite(change_compl["median"]) & (change_compl.index.get_level_values("i_age") > 10), "median"
    ] = 1
    prelim = _calc_n_prelim(esti)
    # print(cname, f"{prelim=}")
    estiy = (last * change_compl["median"]).reindex(last.index).combine_first(last.iloc[prelim:]).sort_index()
    # Uses the less reliable factors only where there are no others
    with_fallback = estiy.combine_first(_apply_factors(last, esti.change_agg_cum, esti))
    if cum:
        estiy, with_fallback = (ys[::-1].cumsum(skipna=False)[::-1] for ys in (estiy, with_fallback))
    ymax = 0.0
    if np.isfinite(estiy.max()):
        ymax = estiy.max()
    lines = ax.plot(xs[prelim:], estiy.iloc[prelim:], label=label, marker="o", color=color)
    cl = lines[0].get_color()
    # Includes the newest reliable week, to connect the lines
    ax.plot(xs[: prelim + 1], estiy.iloc[: prelim + 1], ls="--", color=cl, marker=".")
    newest = last.iloc[: esti.esti_len]
    if show_range:
        ax.fill_between(
            xs[: esti.esti_len], newest * change_compl["low"], newest * change_compl["high"], alpha=0.2, color=cl
        )
    unesti = estiy[~np.isfinite(estiy)]
    if len(unesti) > 0:
        unesti_len = int(unesti.index.get_level_values("i_age").max()) + 1
        # print(cname, f"{len(unesti)=} {unesti_len=}")
        unestiy = with_fallback.iloc[: unesti_len + 1]
        ymax = max(ymax, unestiy.max())
        ax.plot(xs[: unesti_len + 1], unestiy, lw=1, ls=":", mew=0, color=cl)
        if show_range:
            ax.fill_between(
                xs[: esti.esti_len],
                newest * esti.change_agg_inner_cum["low"],
                newest * esti.change_agg_inner_cum["high"],
                alpha=0.1,
                color=cl,
                ls=":",
            )
    return ymax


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
