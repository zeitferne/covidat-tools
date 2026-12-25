# ruff: noqa: PLR2004
import logging
import typing
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

import matplotlib.axis
import matplotlib.colors
import matplotlib.dates
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import seaborn as sns
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.typing import ColorType
from numpy.typing import NDArray

from .covdata import SHORTNAME_BY_BUNDESLAND
from .util import DATAROOT

logger = logging.getLogger(__name__)

un_cmap = "cet_rainbow4"
un_l_cmap = "YlOrRd"


# with plt.rc_context({'axes.prop_cycle': cycler(color=sns.color_palette("rainbow", n_colors=10))}):


def with_palette(palette: str | Sequence[ColorType], n_colors: int = 10) -> AbstractContextManager[None]:
    return plt.rc_context({"axes.prop_cycle": cycler(color=sns.color_palette(palette, n_colors=n_colors))})


def labelend2(
    ax: Axes,
    mms: pd.DataFrame,
    ycol: str,
    cats: str = "Bundesland",
    x: str = "Datum",
    shorten: Callable[[str], str] = lambda c: SHORTNAME_BY_BUNDESLAND[c],
    colorize: Sequence[ColorType] | None = None,
    ends: tuple[bool, bool] = (False, True),
    *,
    border_only: bool = False,
    **kwargs: Any,
) -> None:
    annotargs: dict[str, Any] = {"va": "center"} | kwargs
    for i, bl in enumerate(mms[cats].unique()):
        # print(bl)
        ys = mms[mms[cats] == bl][ycol]
        lastidx = ys.index[-1] if border_only else ys.last_valid_index()
        if lastidx is not None:
            if colorize:
                annotargs["color"] = colorize[i]
            txt = shorten(bl)
            # print(bl, cov.SHORTNAME_BY_BUNDESLAND[bl], (mms["Datum"].iloc[-1], ys.iloc[-1]))
            if ends[1]:
                ax.annotate(
                    txt,
                    (mms[x].loc[lastidx], ys.loc[lastidx]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    **annotargs,
                )
            # print(bl, cov.SHORTNAME_BY_BUNDESLAND[bl], (mms["Datum"].iloc[-1], ys.iloc[-1]))
            firstidx = ys.index[0] if border_only else ys.first_valid_index()
            if ends[0] and (firstidx != lastidx or not ends[1]):
                ax.annotate(
                    txt,
                    (mms[x].loc[firstidx], ys.loc[firstidx]),
                    xytext=(-5, 0),
                    textcoords="offset points",
                    ha="right",
                    **annotargs,
                )


def sortedlabels(
    ax: Axes,
    mms0: pd.DataFrame,
    by: str,
    cat: str = "Bundesland",
    fmtval: Callable[[Any], str] | None = None,
) -> Iterator[tuple[Any, ...]]:
    hls = list(zip(*ax.get_legend_handles_labels(), strict=True))
    label_order = (
        mms0.loc[~pd.isna(mms0[by])]
        .groupby(cat, observed=False)
        .agg({by: "last"})
        .sort_values(by=by, ascending=False)
        .index
    )
    hls = [(handle, label) for handle, label in hls if label in label_order]
    hls.sort(key=lambda hl: np.where(label_order == hl[1]))
    if fmtval:
        for i, (art, bl) in enumerate(hls):
            # vals =  mms0.loc[mms0[cat] == bl, by]
            val = mms0.loc[mms0[cat] == bl, by].dropna().iloc[-1]
            hls[i] = (art, f"{bl}: {fmtval(val)}")
    return zip(*hls, strict=True)


def sum_rows(df: pd.DataFrame, cname: str, csval: str | int, agg: str | dict[str, str] = "sum") -> pd.DataFrame:
    dfsum = df.groupby(level=[n for n in df.index.names if n != cname], sort=False).agg(agg)
    dfsum[cname] = csval
    dfsum.set_index(cname, append=True, inplace=True, verify_integrity=True)
    return dfsum.reorder_levels(typing.cast(list[str], df.index.names))


def add_sum_rows(df: pd.DataFrame, cname: str, csval: str | int, agg: str | dict[str, str] = "sum") -> pd.DataFrame:
    return pd.concat([df, sum_rows(df, cname, csval, agg)])


def plt_mdiff1(
    ax: Axes,
    fs_oo: pd.DataFrame,
    ages_old_oo: pd.DataFrame,
    vcol: str,
    *,
    ndays: int | None,
    logview: bool,
    rwidth: int,
    sharey: bool,
    color: ColorType | None = None,
    weekly: bool = False,
    multiday: bool | None = None,
) -> None:
    newseries = fs_oo[vcol].rolling(rwidth).sum()
    avgseries = fs_oo[vcol].rolling(7).mean()
    if ndays is not None:
        newseries = newseries.iloc[-ndays:]
    else:
        ndays = len(newseries)
    oldseries = (fs_oo[vcol] * 0).add(ages_old_oo[vcol], fill_value=0).rolling(rwidth).sum().iloc[-ndays:]

    def subquery(s: pd.Series) -> pd.Series:
        # return s[(pd.to_datetime("2020-05-01") <= s.index) & (s.index < pd.to_datetime("2020-11-01"))]
        return s

    oldseries = subquery(oldseries)
    newseries = subquery(newseries)
    if sharey:
        oldseries = (oldseries / fs_oo["AnzEinwohner"]) * 100_000
        newseries = (newseries / fs_oo["AnzEinwohner"]) * 100_000
        avgseries = (avgseries / fs_oo["AnzEinwohner"]) * 100_000
    # oldseries = oldseries.loc[oldseries.index >= newseries.index[0]]
    if not logview:
        diffseries = newseries.sub(oldseries, fill_value=0)
        # display(fs_oo.iloc[0]["Bundesland"], diffseries.tail(3), newseries.tail(3))
    if multiday is None:
        multiday = (fs_oo.index[-1] - ages_old_oo.index[-1]).days > 1
    if multiday:
        ax.axvspan(
            ages_old_oo.index[-1] + timedelta(0.5),
            fs_oo.index[-1] + timedelta(0.5),
            in_layout=False,
            zorder=3,
            color=(1, 1, 0),
            alpha=0.1,
            lw=0,
        )
        ax.axvline(
            ages_old_oo.index[-1] + timedelta(0.5),
            color="lightgrey",
            ls=":",
            lw=1,
            snap=True,
            aa=False,
        )
    newstamp = (
        ("Stand " + fs_oo.iloc[-1]["FileDate"].strftime("%a %x")) if "FileDate" in fs_oo.columns else "Letzter Stand"
    )
    oldstamp = "Stand " + ages_old_oo.iloc[-1]["FileDate"].strftime("%a %x")
    if logview:
        ax.plot(newseries, label=newstamp)
        ax.plot(oldseries, label=oldstamp)
    else:
        newlabel = "Neu bis " + newstamp
        minuslabel = "Nach unten korrigiert"
        clnew = "red"
        clold = color or "k"
        cldown = "skyblue"
        if rwidth > 1:
            ax.stackplot(
                newseries.index,
                oldseries,
                diffseries.where(diffseries > 0).fillna(0),
                diffseries.where(diffseries < 0).fillna(0),
                colors=[clold, clnew, cldown],
                lw=0,
                labels=[oldstamp, newlabel, minuslabel],
            )
        else:
            width = 6 if weekly else 0.8
            ax.bar(oldseries.index, oldseries, color=clold, lw=0, label=oldstamp, width=width)
            ax.bar(
                newseries.index,
                newseries.sub(oldseries, fill_value=0).where(newseries > oldseries),
                bottom=oldseries,
                color=clnew,
                lw=0,
                label=newlabel,
                width=width,
            )
            ax.bar(
                newseries.index,
                newseries.sub(oldseries, fill_value=0).where(newseries < oldseries),
                bottom=oldseries,
                color=cldown,
                lw=0,
                label=minuslabel,
                width=width,
            )
            if not sharey:
                ax.set_ylim(top=max(oldseries.max(), newseries.max()) * 1.05)
            if not weekly:
                ax.plot(avgseries.iloc[-ndays - 1 :], ls="--", color="lightgrey")
            # lastval = newseries.iloc[-1]
            # ax.annotate(
            #   format(lastval, ".0f"),
            #   (newbs[-1].get_x() + newbs[-1].get_width(), lastval * 0.95),
            #   color="k",
            #   rotation=90,
            #   fontsize="xx-small",
            #   ha="right",
            #   va="top",
            #   rotation_mode="anchor")


def plt_mdiff(
    fs: pd.DataFrame,
    ages_old: pd.DataFrame,
    catcol: str,
    vcol: str = "AnzahlTot",
    name: str = "COVID-Tote",
    *,
    sharey: bool,
    logview: bool,
    rwidth: int = 14,
    ndays: int = 60,
    color: ColorType | None = None,
    weekly: bool = False,
    multiday: bool | None = None,
) -> tuple[Figure, NDArray[Any]]:
    # sharey=True
    cats = fs[catcol].unique()
    fig, axs = plt.subplots((len(cats) + 1) // 2, 2, figsize=(10, 10), sharex=True, sharey=sharey, squeeze=False)
    # display(g.axes)
    # style=dict(lw=0.5, mew=0, marker=".", markersize=5)
    maxy = 0
    for k, ax in zip(cats, axs.flat, strict=False):
        # print(k)
        fs_oo = fs[fs[catcol] == k].set_index("Datum")
        maxy_oo = fs_oo[vcol].iloc[-ndays:].rolling(rwidth).sum().max()

        if ax in axs.T[0]:
            ax.set_ylabel(name + "/100.000" if sharey else name)
        if ax in axs.T[0] or not sharey:
            # ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator())
            if logview:
                set_logscale(ax)
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=[0.3, 1], numticks=5))
                # print("setscale", k)
            else:
                ax.yaxis.set_major_locator(
                    matplotlib.ticker.MaxNLocator("auto", integer=True, min_n_ticks=min(4, maxy_oo))
                )
            if not sharey:
                ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.0f"))

        if not sharey:
            ax.tick_params(pad=-5, axis="y")
            if maxy_oo >= 10_000:
                ax.tick_params(axis="y", labelsize="x-small" if maxy_oo >= 100_000 else "small")
        ages_old_oo = ages_old[ages_old[catcol] == k].set_index("Datum")
        if (vcol + "Sum") in fs_oo:
            diffsum = fs_oo[vcol + "Sum"].iloc[-1] - ages_old_oo[vcol + "Sum"].iloc[-1]
        else:
            diffsum = fs_oo[vcol].sum() - ages_old_oo[vcol].sum()
        ax.set_title(f"{k} ({diffsum:+n})", y=0.94)
        plt_mdiff1(
            ax,
            fs_oo,
            ages_old_oo,
            vcol,
            ndays=ndays,
            logview=logview,
            rwidth=rwidth,
            sharey=sharey,
            color=color,
            weekly=weekly,
            multiday=multiday,
        )
        maxy = max(fs_oo[vcol].iloc[-ndays:].rolling(rwidth).sum().max(), maxy)
        if ax in axs[-1]:
            idx = fs_oo.index if not ndays else fs_oo.index[-ndays:]
            ndays_real = idx.max() - idx.min()
            set_date_opts(
                ax,
                None if weekly else idx,
                showyear=ndays_real > timedelta(180),
            )
            if weekly:
                ax.set_xlim(idx.min() - timedelta(3), idx.max() + timedelta(6))
            if ndays_real > timedelta(350):
                ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2))
            # ax.set_xlim(left=pd.to_datetime("2021-05-01"), right=pd.to_datetime("2021-9-30"))
        # ax.set_ylim(top=2)
        # break

        if ax is axs.flat[0]:
            fig.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    # print(maxy, sharey)
    fig.subplots_adjust(wspace=0.03 if sharey else (0.11 if maxy >= 10_000 else 0.25))
    if ndays >= 90:
        fig.autofmt_xdate()
    fig.suptitle(f"{name}, {rwidth}-Tage-Summen", y=0.95)
    return fig, axs


Bundesland = pd.CategoricalDtype(
    categories=[
        # Sonderkategorie
        "Österreich",
        # Westösterreich (AT3)
        "Vorarlberg",
        "Tirol",
        "Salzburg",
        "Oberösterreich",
        # Ostösterreich (AT1)
        "Niederösterreich",
        "Wien",
        "Burgenland",
        # Südösterreich (AT2)
        "Steiermark",
        "Kärnten",
    ],
    ordered=False,
)


class StackBarPlotter:
    def __init__(
        self,
        ax: Axes,
        xs: pd.Series | pd.Index | NDArray[Any],
        *,
        allow_negative: bool = False,
        areamode: bool = False,
        **kwargs: Any,
    ) -> None:
        self.ax = ax
        self.xs = xs
        self.kwargs = kwargs
        self.sum_below = np.zeros(len(xs))
        self.areamode = areamode
        self.sum_above: NDArray[np.float64] | None
        if allow_negative:
            self.sum_above = np.zeros(len(xs))
        else:
            self.sum_above = None

    def _doplot(
        self,
        xs: pd.Series | pd.Index | NDArray[Any],
        ys: pd.Series | NDArray[Any],
        bots: NDArray[np.float64],
        kwargs: dict[str, Any],
    ) -> None:
        if self.areamode:
            self.ax.fill_between(xs, bots, bots + ys, **self.kwargs, **kwargs)
        else:
            self.ax.bar(
                xs,
                ys,
                bottom=bots,
                **self.kwargs,
                **kwargs,
            )

    def __call__(self, ys: pd.Series | NDArray[Any], **kwargs: Any) -> None:
        if self.sum_above is not None:
            nolabels = kwargs.copy()
            nolabels["label"] = "_nolegend"
            positive = ys >= 0
            if positive.any():
                self._doplot(
                    self.xs[positive],
                    ys[positive],
                    self.sum_below[positive],
                    kwargs,
                )
                self.sum_below[positive] += ys[positive]
            if not positive.all():
                self._doplot(
                    self.xs[~positive],
                    ys[~positive],
                    self.sum_above[~positive],
                    nolabels,
                )
            self.sum_above[~positive] += ys[~positive]
        else:
            self._doplot(self.xs, ys, self.sum_below, kwargs)
            self.sum_below += ys


def set_logscale(ax: Axes, *, reduced: bool = False, axis: Literal["x", "y"] = "y") -> None:
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log", base=2)
    laxis = ax.yaxis if axis == "y" else ax.xaxis
    laxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=[0.3, 1] if reduced else [0.2, 0.3, 0.5, 1]))
    fmt = matplotlib.ticker.ScalarFormatter(useOffset=False)
    fmt.set_scientific(False)
    laxis.set_major_formatter(fmt)


BUNDESLAND_BY_ID = {
    1: "Burgenland",
    2: "Kärnten",
    3: "Niederösterreich",
    4: "Oberösterreich",
    5: "Salzburg",
    6: "Steiermark",
    7: "Tirol",
    8: "Vorarlberg",
    9: "Wien",
    10: "Österreich",
}


def filterlatest(ds: pd.DataFrame, x: str = "Datum") -> pd.DataFrame:
    return typing.cast(pd.DataFrame, ds[ds[x] == ds[x].iloc[-1]])


def set_percent_opts(ax: Axes, freq: float | None = None, decimals: int | None = 0, xmax: float = 1) -> None:
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=xmax, decimals=decimals))
    if freq is not None:
        ax.get_yaxis().set_major_locator(matplotlib.ticker.MultipleLocator(freq))


def set_date_opts(
    ax: Axes,
    xs: pd.Series | pd.Index | None = None,
    *,
    showyear: bool | None = None,
    showday: bool | None = None,
    week_always: bool = False,
    autoyear: bool = False,
    labelrot: bool = False,
) -> None:
    n = (
        ax.get_xlim()[1] - ax.get_xlim()[0]
        if xs is None
        else (matplotlib.dates.date2num(xs.max()) - matplotlib.dates.date2num(xs.min()))
    )
    # print("n=",n)

    weekly_mode = n <= 120
    ax.xaxis.set_major_locator(
        matplotlib.dates.WeekdayLocator(matplotlib.dates.MONDAY) if weekly_mode else matplotlib.dates.MonthLocator()
    )
    if n >= 330 and showyear is None:
        showyear = True
    if showyear and autoyear:
        # print("autoyear!")
        ax.figure.autofmt_xdate()
    ax.xaxis.set_major_formatter(
        matplotlib.dates.DateFormatter("%d.%m" + (".%y" if showyear else ""))
        if weekly_mode
        else matplotlib.dates.DateFormatter("%b %y" if showyear else "%b")
    )
    if not weekly_mode and week_always:
        ax.xaxis.set_minor_locator(matplotlib.dates.WeekdayLocator(matplotlib.dates.MONDAY))
        ax.grid(which="major", axis="x", lw=1, zorder=-100)
        ax.grid(which="minor", axis="x", lw=0.5, zorder=1)
    if showday or (n <= 43 and showday is None):
        ax.xaxis.set_minor_locator(matplotlib.dates.DayLocator())
        ax.xaxis.set_minor_formatter(matplotlib.dates.DateFormatter("%a"))
        ax.xaxis.set_tick_params(which="major", pad=15)
        ax.xaxis.set_tick_params(which="minor", labelsize="x-small")
    ax.tick_params(axis="x", bottom=True, labelbottom=True)
    if xs is not None and isinstance(xs.min(), date):
        ax.set_xlim(
            left=matplotlib.dates.date2num(xs.min()) - 0.5,
            right=matplotlib.dates.date2num(xs.max()) + 0.5,
        )
    if labelrot:
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")


DS_AGES = "AGES"


def figfineprint(fig: Figure | SubFigure, s: str) -> None:
    # return
    fig.text(
        0,
        0.1,
        s,
        va="top",
        in_layout=False,
        size=6,
        color="grey",
        transform=fig.dpi_scale_trans,
    )


def stampit(fig: Figure | SubFigure, dsource: str = DS_AGES) -> None:
    # return
    figfineprint(fig, f"Rohdatenquelle: {dsource} | Darstellung & Bearbeitung: @zeitferne")


def load_bev(*, ages_age_groups: bool = True) -> pd.Series:
    result = pd.read_csv(
        DATAROOT / "statat-bevstprog/latest/OGD_bevstprog_PR_BEVJD_7.csv", sep=";", encoding="utf-8"
    ).rename(
        columns={
            "C-B00-0": "BundeslandID",
            "C-A10-0": "Jahr",
            "C-GALT5J99-0": "AltersgruppeID5",
            "C-C11-0": "Geschlecht",
            "F-S25V1": "AnzEinwohner",
        }
    )
    result["Jahr"] = result["Jahr"].str.removeprefix("A10-").astype(int)
    result["Datum"] = result["Jahr"].map(lambda y: pd.Period(year=y, freq="Y"))
    result["BundeslandID"] = result["BundeslandID"].str.removeprefix("B00-").astype(int)
    result["Geschlecht"] = result["Geschlecht"].map({"C11-1": "M", "C11-2": "W"})
    result["AltersgruppeID5"] = result["AltersgruppeID5"].str.removeprefix("GALT5J99-").astype(int)
    if ages_age_groups:
        ag_col = "AltersgruppeID"
        result[ag_col] = result["AltersgruppeID5"].map(
            lambda ag5: 1 if ag5 == 1 else 10 if ag5 >= 18 else (ag5 + 2) // 2
        )
    else:
        ag_col = "AgeFrom"
        result[ag_col] = (result["AltersgruppeID5"] - 1) * 5
    return result.groupby(["Datum", "BundeslandID", ag_col, "Geschlecht"])["AnzEinwohner"].sum()


def bev_to_daily(
    statbev: pd.Series, minyear: int = 2020, maxyear: int | None = None, *, add_at_sum: bool = True
) -> pd.Series:
    origlevels = statbev.index.names
    if maxyear is None:
        maxyear = datetime.now(UTC).year + 1
    pandembev = statbev[
        (statbev.index.get_level_values("Datum") >= pd.Period(year=minyear, freq="Y"))
        & (statbev.index.get_level_values("Datum") <= pd.Period(year=maxyear, freq="Y"))
    ]
    catcols = [c for c in pandembev.index.names if c != "Datum"]
    pandembev = pandembev.groupby(catcols).apply(
        lambda s: s.reset_index(catcols, drop=True).to_timestamp().resample("D").interpolate()
    )
    if add_at_sum:
        pandembev = add_sum_rows(pandembev.to_frame(), "BundeslandID", 10)["AnzEinwohner"]
    pandembev.index = typing.cast(pd.MultiIndex, pandembev.index).reorder_levels(origlevels)
    return pandembev
