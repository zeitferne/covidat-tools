"""Plots of weekly deaths, see `deaths` for the data."""

# ruff: noqa: PLR2004
from datetime import date, timedelta
from typing import Any

import matplotlib.dates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from . import cov
from .deaths import DeathRates


def _add_period_label(pdata: pd.DataFrame, periodname: str) -> None:
    years = pdata[periodname]
    pdata[periodname + "_l"] = (
        years.astype(str) + "/" + (years % 100 + 1).astype(str) if periodname.startswith("jun_") else years
    )


def _mark_newyear(ax: Axes, pdata: pd.DataFrame, periodname: str, periodx: str) -> None:
    if periodname.startswith("jun_"):
        newyear = matplotlib.dates.date2num(date(pdata[periodx].dt.year.max(), 1, 1))
        ax.axvline(newyear, color="k", ls="--", zorder=1, lw=1)


def plt_age_group(counts: pd.DataFrame, stamp: str, *, bl: str, agefrom: int, ageto: int) -> None:
    rwidth = 53
    normew = True
    sex = "mf"
    d5x0 = (
        counts.query(f"state == '{bl}' and sex == '{sex}' and age >= {agefrom} and age < {ageto}")
        .groupby("date")[["n", "AnzEinwohner"]]
        .sum()
    ).tail(1000)

    d5x = (d5x0["n"] / d5x0["AnzEinwohner"] * 100_000 if normew else d5x0["n"]).rolling(rwidth).mean()
    fig, ax = plt.subplots()
    # ax = d5x.reset_index().query("date == '2023-02-20'").plot(
    #    x="date", y="n", lw=0, marker="X", color="r", markersize=10, legend=False, ax=ax)
    # d5x["date"] = matplotlib.dates.date2num(d5x["date"])
    ax.plot(d5x, marker=".", lw=0.5 if rwidth < 12 else None, mew=0 if rwidth >= 12 else None)

    ax.set_ylabel("Sterbefälle/100.000 EW & KW" if normew else "Sterbefälle/KW")
    rlabel = "" if rwidth == 1 else f", {rwidth}-KW-Schnitt"
    ttl = f"{bl}: {ax.get_ylabel()}, {agefrom}-<{ageto}-Jährige ({sex}){rlabel}"
    fig.suptitle(ttl, y=0.95)
    print(ttl, stamp)
    ax.set_xlabel("Kalenderwoche bzw. Jahr")
    if len(d5x) > 1000:
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
        ax.xaxis.set_minor_locator(matplotlib.dates.YearLocator())
        # ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator('auto', integer=True))
    elif len(d5x) > 500:
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    else:
        cov.set_date_opts(ax)
        ax.xaxis.set_major_locator(
            matplotlib.dates.MonthLocator(interval=6 if len(d5x) > 400 else 2 if len(d5x) > 100 else 1)
        )
        fig.autofmt_xdate()
    ax.grid(which="minor", alpha=0.5)
    ax.set_title(stamp)
    ax.set_ylim(bottom=0)
    # d5x.plot(lw=0.4)
    # cov.set_date_opts(ax)


def plt_cumulative(rates: DeathRates, periodname: str, periodx: str, periodsum: str) -> None:
    dasr = rates.data
    estimate_count = rates.estimate_count
    maxyear = dasr[periodname].max()
    minyear = maxyear - 10
    selbl = "Österreich"
    pdata = dasr.query(f"state == '{selbl}' and sex == 'mf'").sort_values(
        by="date"
    )  # .sort_values(by="year", ascending=False, kind="stable")
    # pdata.set_index("date")["ycrate"].plot()

    fig, ax = plt.subplots()
    is_old = pdata[periodname] <= minyear
    pdata_old = pdata.loc[is_old]
    pdata_new = pdata[~is_old].copy()
    _add_period_label(pdata_new, periodname)
    # display(pdata_new)
    paln = "tab10"  # cov.un_l_cmap
    pal = sns.color_palette(paln, n_colors=maxyear - minyear)[::-1]
    # pal = pal[1:] + pal[:1]
    pdata_exact = pdata_new if estimate_count == 0 else pdata_new[:-estimate_count]
    drawparams: dict[str, Any] = {
        "x": periodx,
        "sort": False,
        "y": periodsum,
        "hue": periodname + "_l",
        "marker": ".",
        "mew": 0,
        "ax": ax,
    }
    sns.lineplot(pdata_exact, palette=pal, **drawparams)
    if estimate_count > 0:
        estimated = pdata_new[-estimate_count - 1 :]
        sns.lineplot(estimated, ls=":", palette=pal[-estimated[periodname].nunique() :], legend=False, **drawparams)
    # sns.color_palette("plasma", desat=.3, n_colors=pdata_old["year"].nunique()))
    cov.labelend2(ax, pdata_new, periodsum, cats=periodname, x=periodx, shorten=lambda y: str(y % 100), colorize=pal)
    ax.set_ylim(*ax.get_ylim())
    # display(periodx, periodsum, periodname, pdata_old.dtypes)
    sns.lineplot(
        pdata_old,
        x=periodx,
        sort=False,
        y=periodsum,
        zorder=1,
        hue=periodname,
        palette="Greys",
        alpha=0.5,
        lw=0.7,
        units=periodname,
        estimator=None,
        legend=False,
        ax=ax,
    )
    if "date" in periodx:
        cov.set_date_opts(ax, showyear=False)
    # cov.labelend2(ax, pdata_old, periodsum, cats=periodname, x=periodx, shorten = lambda y: format(y % 100, "02d"))
    # sns.lineplot(pdata_new, x="week", y="rate", hue="year", palette="Paired")
    ax.legend(ncol=4)
    ax.set_ylabel("Altersstandardisierte Sterberate (Promille)")
    if "date" not in periodx:
        ax.set_xlabel("Kalenderwoche" + (" (im Folgejahr weiternummeriert)" if periodx.startswith("jun_") else ""))
    else:
        ax.set_xlabel("")
    fig.suptitle(
        f"{selbl}: Altersstandardisierte Sterberaten",
        # y=0.96
    )
    ax.set_title(
        "Kumulative Summe der Differenz der wöchentlichen Sterberate zum Allzeit-Wochen-Minimum von "
        + str(pdata["rate"].min())
        + "\n"
        + rates.longstamp
    )
    _mark_newyear(ax, pdata_new, periodname, periodx)
    # ax.xaxis.set_major_formatter(lambda x, _: str((int(x - 1) + 25) % 53 + 1))


def plt_weekly(rates: DeathRates, periodname: str, periodx: str, selbl: str = "Österreich") -> None:
    dasr = rates.data
    estimate_count = rates.estimate_count
    firstnew = dasr[periodname].unique()[-10]
    pdata_new = dasr.query(f"state == '{selbl}' and sex == 'mf' and {periodname} >= {firstnew}").copy()
    _add_period_label(pdata_new, periodname)
    pdata_old = dasr.query(f"state == '{selbl}' and sex == 'mf' and {periodname} < {firstnew} and {periodname} >= 2000")
    lastyear_name = pdata_new[periodname].max()
    lastyear = pdata_new[pdata_new[periodname] == lastyear_name]
    pal = sns.color_palette(n_colors=pdata_new[periodname].nunique())[::-1]
    # pal = pal[1:] + pal[:1]
    fig, ax = plt.subplots()
    drawparams: dict[str, Any] = {
        "x": periodx,
        "sort": False,
        "y": "rate",
        "hue": periodname + "_l",
        "marker": ".",
        "mew": 0,
        "ax": ax,
    }
    sns.lineplot(
        pdata_new[pdata_new[periodname] != lastyear_name],
        palette=pal[:-1],
        # size=[2] * (len(pdata_new) - len(lastyear)) + [3] * len(lastyear)
        **drawparams,
    )
    drawparams |= {"palette": pal[-1:], "lw": 2}
    if estimate_count == 0:
        sns.lineplot(lastyear, markersize=10, **drawparams)
    else:
        sns.lineplot(lastyear.iloc[:-estimate_count], markersize=10, **drawparams)
        sns.lineplot(lastyear.iloc[-estimate_count - 1 :], ls=":", markersize=7, legend=False, **drawparams)
    ax.set_ylim(*ax.get_ylim())
    sns.lineplot(
        pdata_old,
        x=periodx,
        sort=False,
        y="rate",
        legend=False,
        hue=periodname,
        palette="Greys",
        mew=0,
        color="k",
        alpha=0.4,
        units=periodname,
        estimator=None,
        zorder=1,
        lw=0.7,
        ax=ax,
    )
    # sns.color_palette("plasma", desat=.3, n_colors=pdata_old["year"].nunique()))
    labelparams: dict[str, Any] = {
        "ax": ax,
        "mms": pdata_new,
        "ycol": "rate",
        "cats": periodname,
        "x": periodx,
        "colorize": pal,
    }
    if periodname.startswith("jun_"):
        cov.labelend2(**labelparams, shorten=lambda y: str(y % 100), ends=(True, False))
        lastseason = pdata_new[periodname].iloc[-1]
        lastlinedata = pdata_new[pdata_new[periodname] == lastseason]
        over_jan = lastlinedata["year"].iloc[0] != lastlinedata["year"].iloc[-1]
        cov.labelend2(
            **labelparams,
            shorten=lambda y: str(y % 100 + 1 if over_jan or y != lastseason else y % 100),
            ends=(False, True),
        )
    else:
        cov.labelend2(**labelparams, shorten=lambda y: str(y % 100), ends=(True, True))
    cov.set_date_opts(ax, showyear=False)
    ax.set_ylabel("Altersstandardisierte Sterberate (Promille)")
    # ax.set_xlabel("Kalenderwoche (im Folgejahr weiternummeriert)")
    fig.suptitle(f"{selbl}: Altersstandardisierte Sterberaten je Kalenderwoche", y=0.96)
    ax.set_title(rates.longstamp + rates.estimate_disclaimer)
    ax.legend()
    ax.set_xlabel("")
    _mark_newyear(ax, pdata_new, periodname, periodx)


def plt_states_cumulative(rates: DeathRates, year: int) -> None:
    pal = sns.color_palette("tab10", n_colors=9)
    periodname = "jun_year"
    periodx = "date"
    cratename = "jycprate"
    pdata = rates.data.query(f"{periodname} == {year} and sex == 'mf' and state_id != 0").copy()
    rate_min0 = pdata["rate"].min()
    pdata["prate"] = pdata["rate"] - rate_min0
    pdata["jycprate"] = pdata.groupby(["jun_year", "state_id", "sex"])["prate"].cumsum()
    pdata["ycprate"] = pdata.groupby(["year", "state_id", "sex"])["prate"].cumsum()
    fig, ax = plt.subplots()
    sns.lineplot(
        pdata, sort=False, x=periodx, y=cratename, hue="state", palette=pal, marker=".", mew=0, ax=ax
    )  # sns.color_palette("plasma", desat=.3, n_colors=pdata_old["year"].nunique()))
    cov.labelend2(ax, pdata, cratename, cats="state", x=periodx, colorize=pal, ends=(True, True))
    ax.set_ylabel("Altersstandardisierte Sterberate kumulativ (Promille)")
    # ax.set_xlabel("Kalenderwoche")
    ax.legend(ncol=2)
    fig.suptitle(
        f"Österreich: Altersstandardisierte Sterberaten {year}",
        # y=0.96
    )
    ax.set_title(
        "Kumulative Summe der Differenz der wöchentlichen Sterberate zum Wochen-Minimum im Ausschnitt ("
        + str(rate_min0)
        + ")\n"
        + rates.longstamp
    )
    cov.set_date_opts(ax)
    ax.set_xlabel("")


def plt_states_rolling(rates: DeathRates) -> None:
    pdata = rates.data.query("sex == 'mf' and state_id != 0").copy().set_index(["date", "state_id"])
    rwidth = 3
    pdata["rrate"] = pdata["rate"].groupby("state_id").transform(lambda s: s.rolling(rwidth).mean())
    pdata.reset_index(inplace=True)
    pdata = pdata[pdata["date"] >= pdata.iloc[-1]["date"] - timedelta(400)]
    fig, ax = plt.subplots()
    sns.lineplot(
        pdata,
        sort=False,
        x="date",
        y="rrate",
        hue="state",
        palette="tab10",
        # marker=".", mew=0,
        alpha=0.8,
        ax=ax,
    )  # sns.color_palette("plasma", desat=.3, n_colors=pdata_old["year"].nunique()))
    cov.labelend2(ax, pdata, "rrate", cats="state", x="date", colorize=sns.color_palette(n_colors=9), ends=(True, True))
    ax.set_ylabel("Altersstandardisierte Sterberate pro Woche (Promille)")
    # ax.set_xlabel("Kalenderwoche")
    fig.legend(loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.97))
    if legend := ax.get_legend():
        legend.remove()
    fig.suptitle(f"Österreich: Altersstandardisierte Sterberaten, {rwidth}-Wochen-Schnitt (nachlaufend)", y=1.02)
    ax.set_title(rates.longstamp, y=1.1)
    # ax.set_title(
    #     "Kumulative Summe der Differenz der wöchentlichen Sterberate zum Wochen-Minimum im Ausschnitt ("
    #     + str(rate_min0)
    #     + ")"
    # )
    cov.set_date_opts(ax)
    fig.autofmt_xdate()
    # ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2))
    # ax.xaxis.set_minor_locator(matplotlib.dates.MonthLocator())
    # ax.grid(which="minor", axis="x", lw=0.3)
    ax.set_xlabel("")


def plt_history(rates: DeathRates) -> None:
    bl = "Österreich"
    pdata = rates.data.query(f"state == '{bl}' and sex == 'mf'").set_index("date")["rate"]
    rwidth = 12
    # start = pd.to_datetime("1999-01-01")
    fig, ax = plt.subplots(layout="constrained")
    # ax.plot(pdata.rolling(53).quantile(0.1).loc[start:],
    #         label="10. Perzentil über 53 Wochen")
    ax.plot(pdata.rolling(rwidth).mean(), label=f"{rwidth}-Wochen-Schnitt", color="C1")  # .loc[start:],
    m = ax.get_ylim()[1]
    ax.plot(
        pdata,
        marker=".",
        mew=0,
        lw=0,
        label="Einzelwochen (Jahre 2000, 2003 oben abgeschnitten)",
        color="C1",
        alpha=0.4,
    )  # .loc[start:],
    ax.set_ylim(top=m)
    # ax.set_ylim(*ax.get_ylim())
    # ax.plot(pdata.rolling(53).quantile(0.9).loc[start:],
    #        label="90. Perzentil über 53 Wochen", color="C2")
    # ax.plot(pdata.loc[start:], color="grey", lw=0.7, label="Altersstandardisierte Sterberate/Woche",
    #       zorder=1)
    fig.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(f"{bl}: Altersstandardisierte Sterberaten", y=1.06)
    ax.set_title(rates.longstamp)
    ax.set_ylabel("Altersstandardisierte Sterberate (Promille)")
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
    ax.xaxis.set_minor_locator(matplotlib.dates.YearLocator())
    ax.grid(which="minor", alpha=0.5)
    # ax.set_xlim(left=pd.to_datetime("2015-01-01"))
