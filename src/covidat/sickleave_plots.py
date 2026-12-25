"""Plots and tables of sick leave, see `sickleave` for the data."""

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

from . import cov
from .sickleave import KS_ANCHOR_MONTH

DATASOURCE = "Monatsberichte des österr. Dachverband der Sozialversicherungsträger"
MONTHS = ["Jän", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]


def plt_yoy(ks: pd.DataFrame, y: str, bl: str, empl: str = "Insgesamt") -> None:
    whatlabel = (
        "Krankenstandfälle/Monat (30-Tage-normiert)"
        if y == "cases_pp_n30"
        else "Laufende Krankenstände am Monatsende"
        if y == "active_end_pp"
        else None
    )
    empllabel = "" if empl == "Insgesamt" else f" (nur {empl})"
    fig, ax = plt.subplots()
    # display(ks.dtypes)
    # ax.set_xlabels(["])
    blq = "Insgesamt" if bl == "Österreich" else bl
    pdata = ks.query(f"insurer == '{blq}' and employment == '{empl}'").sort_index().reset_index()
    pal = sns.color_palette("tab10", n_colors=pdata["jun_year_l"].nunique())[::-1]
    markersize = 9
    lw = 3
    pltargs: dict[str, Any] = {
        "ax": ax,
        "x": "jun_month",
        "y": y,
        "hue": "jun_year_l",
        "palette": pal,
        "sort": False,
        "markersize": markersize,
    }
    sns.lineplot(
        pdata,
        # lw=3,
        # size=pdata["jun_year_l"].map(lambda y: 3 if y == pdata.iloc[0]["jun_year_l"] else 2),
        # sizes=(2, 4),
        marker="o" if y != "active_end_pp" else None,
        lw=lw,
        **pltargs,
    )
    extrahandles = []
    if y == "active_end_pp":
        wday = pdata["date"].dt.end_time.dt.dayofweek
        is_weekend = wday > 4
        is_monday = wday == 0
        pd0 = pdata.copy()
        pd0.loc[is_monday | is_weekend, y] = np.nan
        sns.lineplot(pd0, marker="o", lw=0, **pltargs, legend=False)
        pd0 = pdata.copy()
        pd0.loc[~is_monday, y] = np.nan
        sns.lineplot(pd0, marker="X", lw=0, **pltargs, legend=False, mew=0)
        extrahandles += [
            matplotlib.lines.Line2D([], [], color="k", lw=lw, markersize=markersize, label="Mo", marker="X"),
            matplotlib.lines.Line2D([], [], color="k", lw=lw, markersize=markersize, label="Di-Fr", marker="o"),
            matplotlib.lines.Line2D([], [], color="k", lw=lw, markersize=markersize, label="Sa/So"),
        ]
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
    else:
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))

    cov.set_percent_opts(ax)
    if KS_ANCHOR_MONTH != 12:
        ax.axvline(12 - KS_ANCHOR_MONTH + 1 - 0.5, color="k", ls="--", lw=1, zorder=1)
    ax.set_xticks(np.arange(1, 12 + 1))
    ax.set_xticklabels(MONTHS[KS_ANCHOR_MONTH:] + MONTHS[:KS_ANCHOR_MONTH])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Monat")
    # ax.set_ylabel("Anteil der Versicherten (30-Tage-normiert)")
    ax.set_ylabel("Fälle/Versicherte")
    # fig.suptitle("Aktive Krankenstandfälle am Monatsende als Anteil der Versicherten", y=0.93)
    ttl = f"{bl}{empllabel}: {whatlabel} als Anteil der Versicherten"
    fig.suptitle(ttl, y=0.93)

    lastlinedata = pdata[pdata["jun_year"] == pdata["jun_year"].max()]
    last_over_jan = lastlinedata["date"].iloc[0].year != lastlinedata["date"].iloc[-1].year
    kwargs: dict[str, Any] = {"ax": ax, "mms": pdata, "ycol": y, "cats": "jun_year", "x": "jun_month", "colorize": pal}
    display(
        pdata.assign(Jahr=pdata["date"].dt.year, Monat=pdata["date"].dt.month)
        .pivot(index="Jahr", columns="Monat", values=y)
        .style.set_caption(ttl + " [%]")
        .format(formatter=lambda v: f"{cast(float, v) * 100:.1f}")
    )
    cov.labelend2(
        **kwargs,
        shorten=lambda x: str(
            (x + 1 if x != lastlinedata["jun_year"].iloc[-1] or KS_ANCHOR_MONTH == 12 or last_over_jan else x) % 100
        ),
    )
    cov.labelend2(
        **kwargs,
        ends=(True, False),
        shorten=lambda x: str((x + 1) % 100) if x == 2016 or KS_ANCHOR_MONTH == 12 else str(x % 100),
    )

    cov.stampit(fig, DATASOURCE)
    ax.legend(handles=ax.get_legend_handles_labels()[0] + extrahandles, ncol=3, title="Jahr bzw. Saison")


def plt_by_state(ks: pd.DataFrame) -> None:
    fig, ax = plt.subplots(layout="constrained")
    ks0 = ks.query("employment == 'Insgesamt'").reset_index()  # .query("employment == 'angest'").reset_index()
    sns.lineplot(
        ks0.query(
            "insurer in ('Vorarlberg', 'Tirol', 'Salzburg', 'Oberösterreich', 'Kärnten', "
            "'Steiermark', 'Niederösterreich', 'Wien', 'Burgenland')"
        ),
        hue="insurer",  # style="employment",
        x="m_start",
        y="cases_pp_n30",
        marker=".",
        mew=0,
        ax=ax,
    )
    cov.set_percent_opts(ax, decimals=1)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.xaxis.set_minor_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.xaxis.set_minor_locator(matplotlib.dates.MonthLocator([1, 4, 7, 10]))
    ax.set_ylim(bottom=0)

    ax.grid(which="minor", lw=0.3)
    # fig.autofmt_xdate()
    ax.tick_params(axis="x", which="major", pad=11)
    # cov.set_logscale(ax)
    ax.legend(ncol=2, loc="lower left")
    fig.suptitle("Krankenstandzugang/Monat (normiert auf 30 Tage) in % der Versicherten")
    ax.set_title("Arbeiter + Angestellte, je Versichernder ÖGK")
    ax.set_xlabel("Monat")
    ax.set_ylabel("Fälle/Versicherte (30-Tage-normiert)")
    ax.set_xlim(ks0["m_start"].min() - timedelta(14), ks.index.get_level_values("date").max().end_time + timedelta(62))
    cov.stampit(fig, DATASOURCE)


def plt_by_employment(ks: pd.DataFrame) -> None:
    logscale = False
    fig, ax = plt.subplots(layout="constrained")
    if logscale:
        cov.set_logscale(ax)
    fig.suptitle("Krankenstandzugang/Monat (normiert auf 30 Tage) in % der Versicherten")
    ax.set_title("Über alle im Bericht erfassten Träger, je Arbeitsverhältnis")

    pdata = ks.query("insurer == 'Insgesamt'").reset_index()
    pargs: dict[str, Any] = {"x": "m_start", "y": "cases_pp_n30", "estimator": None, "marker": ".", "mew": 0, "ax": ax}
    sns.lineplot(pdata.query("employment != 'Insgesamt'"), hue="employment", ls="--", **pargs)
    sns.lineplot(
        pdata.query("employment == 'Insgesamt'"), lw=2, markersize=10, color="grey", label="Insgesamt", **pargs
    )
    cov.set_percent_opts(ax, decimals=1)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.xaxis.set_minor_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.xaxis.set_minor_locator(matplotlib.dates.MonthLocator([1, 4, 7, 10]))
    ax.grid(which="minor", lw=0.3)
    # fig.autofmt_xdate()
    ax.tick_params(axis="x", which="major", pad=11)
    if not logscale:
        ax.set_ylim(bottom=0)
    ax.set_xlim(pdata["m_start"].min() - timedelta(14), pdata["date"].max().end_time + timedelta(62))

    ax.set_xlabel("Monat")
    ax.set_ylabel("Fälle/Versicherte (30-Tage-normiert)")

    ax.legend()
    cov.stampit(fig, DATASOURCE)


def display_yearly(ks: pd.DataFrame) -> None:
    ksogk = ks.xs("Insgesamt", level="employment").query("insurer == 'Insgesamt'")  # xs("Insgesamt", level="insurer")
    display(
        ksogk.groupby([pd.PeriodIndex(ksogk.index.get_level_values("date")).year.rename("Jahr")])
        .agg({"cases": "sum", "insured": "mean", "cases_pp_raw": "sum"})
        .rename(
            columns={
                "cases": "Krankenstandfälle",
                "insured": "Im Schnitt versichert (ca.)",
                "cases_pp_raw": "Fälle/Versicherte (ca.)",
            }
        )
        .style.format(formatter=lambda v: f"{v:,.0f}".replace(",", " "))
        .format(subset=["Fälle/Versicherte (ca.)"], formatter=lambda v: f"{v:.2f}")
    )
