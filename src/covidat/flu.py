"""Influenza positives in the Austrian sentinel system (AGES/DINÖ)."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from matplotlib.axes import Axes

from . import cov
from .util import DATAROOT

POSRATE_COL = "Positiv-Rate (positive Proben/Untersuchte Proben)"


@dataclass(frozen=True, kw_only=True)
class FluSeason:
    name: str
    """Display name, e.g. "2026/27"."""

    data: pd.DataFrame
    """The table as published, indexed by calendar week (as string)."""

    @property
    def case_cols(self) -> list[str]:
        return [c for c in self.data.columns if " Fall" in c]

    @property
    def n_positive(self) -> pd.Series[float]:
        return self.data[self.case_cols].sum(axis=1, skipna=False)

    @property
    def n_tests(self) -> pd.Series[float]:
        """Not published, thus estimated from the (rounded) positive rate."""
        return (self.n_positive / self.data[POSRATE_COL]).round()

    @property
    def stamp(self) -> str:
        return f"Influenza in Österreich, Sentinel-Proben {self.name} (AGES/DINÖ)"


def load_season(name: str, tstamp: str = "latest") -> FluSeason:
    tables = pd.read_html(
        DATAROOT / f"ages-epi-misc/grippe_{tstamp}.html",
        match="Influenza A/H3N2 Fall",
        thousands=".",
        decimal=",",
    )
    if len(tables) != 1:
        raise ValueError(f"Expected one table, found {len(tables)}")
    data = tables[0]
    data.rename(columns={"Week": "Woche"}, errors="ignore", inplace=True)
    data["Woche"] = data["Woche"].astype(str)
    data.set_index("Woche", inplace=True, verify_integrity=True)
    return FluSeason(name=name, data=data)


def _set_week_ticks(ax: Axes, weeks: pd.Index[str]) -> None:
    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels([str(x) for x in weeks])


def plt_casesum(*seasons: FluSeason) -> None:
    fig, ax = plt.subplots(layout="constrained")
    ax2 = ax.twinx()
    fig.suptitle("Influenza in Österreich: Positive Proben/Woche im Sentinelsystem (Q: AGES/DINÖ)")
    for season in seasons:
        lns = ax.plot(season.n_positive, label="Anzahl positiv " + season.name, marker="o")
        ax2.plot(
            season.data[POSRATE_COL],
            label="Positivrate " + season.name,
            marker="s",
            color=lns[0].get_color(),
            ls="--",
            lw=1,
        )
    ax2.grid(visible=False)
    ax.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    cov.set_percent_opts(ax2)
    ax.legend(loc="upper left", fontsize="large")
    ax2.legend(loc="upper right", fontsize="large")
    ax.set_ylabel("Anzahl positiver Sentinelproben")
    ax2.set_ylabel("Positivrate in Sentinelproben")
    ax.set_xlabel("Kalenderwoche")


def plt_posrate(season: FluSeason) -> None:
    ppos = season.data[season.case_cols].div(season.n_tests, axis=0)
    # display(season.n_tests)
    # display(season.data[season.case_cols])
    ppos.rename(columns={c: "% " + c.replace(" Fall", "-positiv") for c in ppos.columns}, inplace=True)
    color = [f"C{i}" for i in range(len(ppos.columns))]
    fig, ax = plt.subplots()
    ppos.plot(ax=ax, color=color)
    ppos.where(lambda x: x != 0).plot(ax=ax, lw=0, marker="o", markersize=10, alpha=0.8, color=color, legend=False)
    ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 0.05))
    cov.set_percent_opts(ax)
    ax.set_ylabel("Positivrate")
    fig.suptitle(season.stamp, y=0.93)
    _set_week_ticks(ax, ppos.index)


def plt_posrate_and_cnt(season: FluSeason) -> None:
    fig, ax = plt.subplots()
    season.data.plot(y=season.case_cols, ax=ax, marker="o", markersize=10, alpha=0.8, legend=False)
    cov.set_logscale(ax)
    ax2 = ax.twinx()
    season.data.plot(y=[POSRATE_COL], ax=ax2, color="k", marker="s", markersize=4, legend=False)
    ax2.grid(visible=False)
    fig.suptitle(season.stamp, y=1.05)
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1))
    ax.set_ylabel("Anzahl positiver Proben (log)")
    ax2.set_ylabel("Positivrate")
    cov.set_percent_opts(ax2)
    ax.set_ylim(bottom=0.9)
    ax2.set_ylim(bottom=0, top=max(ax2.get_ylim()[1], 0.05))
    _set_week_ticks(ax, season.data.index)


def plt_ntest(season: FluSeason) -> None:
    ntest = season.n_tests
    fig, ax = plt.subplots()
    ntest.plot(ax=ax, marker="o")
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:.0f}"))
    fig.suptitle(season.name + ": Anzahl Sentinel-Proben (positiv+negativ) / KW (geschätzt)", y=0.93)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    _set_week_ticks(ax, ntest.index)
