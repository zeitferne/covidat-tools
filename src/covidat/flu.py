"""Influenza positives in the Austrian sentinel system (AGES/DINÖ), and sick leave due to respiratory infections."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from io import StringIO

import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from matplotlib.axes import Axes

from . import cov
from .util import DATAROOT

POSRATE_COL = "Positiv-Rate (positive Proben/Untersuchte Proben)"

SEASON_START_WEEK = 40


@dataclass(frozen=True, kw_only=True)
class FluSeason:
    name: str
    """Display name, e.g. "2026/27"."""

    data: pd.DataFrame
    """The table as published, indexed by calendar week (as string)."""

    sick_leave: pd.Series[float]
    """Reported sick leaves due to acute respiratory infections (ARI) per 100,000 insured, indexed by calendar week.

    AGES does not state whether these are only new ones.
    """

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


def _season_name(page: str) -> str:
    """Get the season from the heading of the table, which ends e.g. with "KW 40-51, 2026/2027"."""
    names = re.findall(r"<h3[^>]*>[^<]*Sentinel-Proben[^<]*, (\d{4}/)\d{2}(\d{2})\s*</h3>", page)
    if len(names) != 1:
        raise ValueError(f"Expected one table heading with a season, found {len(names)}")
    return "".join(names[0])


def _parse_table(page: str, match: str) -> pd.DataFrame:
    tables = pd.read_html(StringIO(page), match=match, thousands=".", decimal=",")
    if len(tables) != 1:
        raise ValueError(f"Expected one table with {match!r}, found {len(tables)}")
    data = tables[0]
    data.rename(columns={"Week": "Woche"}, errors="ignore", inplace=True)
    data["Woche"] = data["Woche"].astype(str)
    data.set_index("Woche", inplace=True, verify_integrity=True)
    return data


def _parse_season(name: str, page: str) -> FluSeason:
    ari = _parse_table(page, "ARI.Krankenstände")
    # Until January 2025, the column name included the insurer (OÖGKK, i.e. only Upper Austria). The older values
    # did not change when it was removed. For a short time in 2023, there was also a column for the KGKK.
    ari_cols = [c for c in ari.columns if re.fullmatch("ARI[- ]Krankenstände( OÖGKK)?", c)]
    if len(ari_cols) != 1:
        raise ValueError(f"Expected one sick leave column, found {ari_cols}")
    return FluSeason(name=name, data=_parse_table(page, "Influenza A/H3N2 Fall"), sick_leave=ari[ari_cols[0]])


def load_seasons(count: int) -> list[FluSeason]:
    """Load the most recent seasons (up to `count`, if there are enough), oldest first.

    The page only has the table of one season, so for each season, the last download that still has it is used.
    AGES switches to the new season in October, until then the most recent season is the one of the last winter.
    """
    pages: dict[str, str] = {}
    for path in sorted((DATAROOT / "ages-epi-misc").glob("grippe_2*.html"), reverse=True):
        page = path.read_text(encoding="utf-8")
        try:
            name = _season_name(page)
        except ValueError as e:
            e.add_note(f"In {path}")
            raise
        if name not in pages:
            pages[name] = page
            if len(pages) == count:
                break
    if not pages:
        raise ValueError("No seasons found")
    return [_parse_season(name, page) for name, page in sorted(pages.items())]


def _set_week_ticks(ax: Axes, weeks: pd.Index[str]) -> None:
    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels([str(x) for x in weeks])


def _week_order(indexes: Iterable[pd.Index[str]]) -> pd.Index[str]:
    """All weeks in any of the indexes, in the order of a season. Only some years have a week 53."""
    weeks = {week for index in indexes for week in index}
    return pd.Index(sorted(weeks, key=lambda week: (int(week) < SEASON_START_WEEK, int(week))))


def _season_colors(n_seasons: int) -> list[str]:
    """Colors for seasons that are plotted oldest first, so that the newest has the first color and is in front."""
    return [f"C{i}" for i in reversed(range(n_seasons))]


def plt_casesum(*seasons: FluSeason) -> None:
    weeks = _week_order(season.data.index for season in seasons)
    fig, ax = plt.subplots(layout="constrained")
    ax2 = ax.twinx()
    fig.suptitle("Influenza in Österreich: Positive Proben/Woche im Sentinelsystem (Q: AGES/DINÖ)")
    for season, color in zip(seasons, _season_colors(len(seasons)), strict=True):
        # Not reindexed, as a missing week 53 would interrupt the line.
        x = weeks.get_indexer(season.data.index)
        ax.plot(x, season.n_positive, label="Anzahl positiv " + season.name, marker="o", color=color)
        ax2.plot(
            x,
            season.data[POSRATE_COL],
            label="Positivrate " + season.name,
            marker="s",
            color=color,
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
    _set_week_ticks(ax, weeks)


def plt_sick_leave(*seasons: FluSeason) -> None:
    weeks = _week_order(season.sick_leave.index for season in seasons)
    fig, ax = plt.subplots(layout="constrained")
    fig.suptitle("Gemeldete Krankenstände wegen akuter Atemwegsinfekte (ARI) pro Woche (Q: AGES)")
    for season, color in zip(seasons, _season_colors(len(seasons)), strict=True):
        # Not reindexed, as a missing week 53 would interrupt the line.
        x = weeks.get_indexer(season.sick_leave.index)
        ax.plot(x, season.sick_leave, label=season.name, marker="o", color=color)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize="large", title="Saison")
    cov.set_percent_opts(ax, xmax=100_000, decimals=1)
    ax.set_ylabel("Gemeldete ARI-Krankenstände/Woche in % der Versicherten")
    ax.set_xlabel("Kalenderwoche")
    _set_week_ticks(ax, weeks)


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
