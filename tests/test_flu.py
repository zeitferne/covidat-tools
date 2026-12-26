from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from covidat import flu

PAGE = """<html><body>
<h3 class=" "> Anzahl von Grippe pro Kalenderwoche (KW), Österreich, KW 40-41, {season} </h3>
<table><tr><th>Woche</th><th>Saison {season}</th></tr><tr><td>40</td><td>1.234</td></tr></table>
<H3>Gemeldete ARI bedingte Krankenstände, {weeks}, {season}</H3>
<table>
<tr><th>Woche</th>{sick_leave_header}<th>ILI alle Altersgruppen</th></tr>
<tr><td>40</td>{sick_leave}<td>2.178</td></tr>
</table>
<h3 class=" "> Anteil positiv bei untersuchten Sentinel-Proben per KW, Österreich, {weeks}, {season} </h3>
<table>
<tr><th>{weekcol}</th><th>Influenza A/H3N2 Fall</th><th>Positiv-Rate (positive Proben/Untersuchte Proben)</th></tr>
<tr><td>40</td><td>{positive}</td><td>0,25</td></tr>
<tr><td>41</td><td>NA</td><td>NA</td></tr>
</table>
</body></html>"""


@pytest.fixture
def datadir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(flu, "DATAROOT", tmp_path)
    result = tmp_path / "ages-epi-misc"
    result.mkdir()
    return result


def _write(
    datadir: Path,
    tstamp: str,
    season: str,
    positive: int,
    *,
    weeks: str = "KW 40-41",
    weekcol: str = "Woche",
    sick_leave: dict[str, str] | None = None,
) -> None:
    sick_leave = sick_leave or {"ARI-Krankenstände": "1.684"}
    page = PAGE.format(
        season=season,
        positive=positive,
        weeks=weeks,
        weekcol=weekcol,
        sick_leave_header="".join(f"<th>{c}</th>" for c in sick_leave),
        sick_leave="".join(f"<td>{v}</td>" for v in sick_leave.values()),
    )
    (datadir / f"grippe_{tstamp}.html").write_text(page, encoding="utf-8")


def test_load_seasons_uses_last_download_of_each_season(datadir: Path) -> None:
    _write(datadir, "20241001_000000", "2023/2024", 1)
    _write(datadir, "20250501_000000", "2024/2025", 2)
    _write(datadir, "20251001_000000", "2024/2025", 3, weekcol="Week")
    _write(datadir, "20251008_000000", "2025/2026", 4, weeks="KW 40")
    _write(datadir, "20260101_000000", "2025/2026", 5)
    (datadir / "grippe_latest.html").symlink_to("grippe_20260101_000000.html")

    prev, cur = flu.load_seasons(2)

    assert [prev.name, cur.name] == ["2024/25", "2025/26"]
    assert prev.n_positive["40"] == 3
    assert cur.n_positive["40"] == 5
    assert cur.n_tests["40"] == 20
    assert [s.name for s in flu.load_seasons(3)] == ["2023/24", "2024/25", "2025/26"]


def test_load_seasons_returns_fewer_if_not_available(datadir: Path) -> None:
    _write(datadir, "20260101_000000", "2025/2026", 1)
    assert [s.name for s in flu.load_seasons(2)] == ["2025/26"]


def test_load_seasons_fails_without_data(datadir: Path) -> None:
    assert not list(datadir.iterdir())
    with pytest.raises(ValueError, match="No seasons found"):
        flu.load_seasons(2)


def test_load_seasons_fails_without_season_in_heading(datadir: Path) -> None:
    _write(datadir, "20260101_000000", "neue Saison", 1)
    with pytest.raises(ValueError, match="Expected one table heading"):
        flu.load_seasons(2)


def test_load_seasons_finds_sick_leave_column(datadir: Path) -> None:
    old_columns = {"ARI Krankenstände KGKK": "999", "ARI Krankenstände OÖGKK": "1.561"}
    _write(datadir, "20231122_000000", "2023/2024", 1, sick_leave=old_columns)
    _write(datadir, "20260101_000000", "2025/2026", 1)
    assert [s.sick_leave["40"] for s in flu.load_seasons(2)] == [1561, 1684]


def test_load_seasons_fails_without_sick_leave_column(datadir: Path) -> None:
    _write(datadir, "20260101_000000", "2025/2026", 1, sick_leave={"ARI-Krankenstände Wien": "1"})
    with pytest.raises(ValueError, match="Expected one sick leave column"):
        flu.load_seasons(1)


def _season(name: str, weeks: list[str]) -> flu.FluSeason:
    data = pd.DataFrame({"Influenza B Fall": range(1, len(weeks) + 1), flu.POSRATE_COL: 0.5}, index=weeks)
    return flu.FluSeason(name=name, data=data, sick_leave=pd.Series(1000.0, index=weeks))


@pytest.mark.parametrize("plot", [flu.plt_casesum, flu.plt_sick_leave])
def test_season_comparison_shows_week_53_before_week_1(plot: Callable[..., None]) -> None:
    plot(_season("2025/26", ["51", "52", "1", "2"]), _season("2026/27", ["51", "52", "53", "1", "2"]))

    axes = plt.gcf().axes
    assert [t.get_text() for t in axes[0].get_xticklabels()] == ["51", "52", "53", "1", "2"]
    for axis in axes:
        assert [list(line.get_xdata()) for line in axis.lines] == [[0, 1, 3, 4], [0, 1, 2, 3, 4]]


@pytest.mark.parametrize("plot", [flu.plt_casesum, flu.plt_sick_leave])
def test_season_comparison_has_newest_season_in_front_with_first_color(plot: Callable[..., None]) -> None:
    plot(*[_season(name, ["40", "41"]) for name in ("2024/25", "2025/26", "2026/27")])

    for axis in plt.gcf().axes:
        assert [line.get_color() for line in axis.lines] == ["C2", "C1", "C0"]
        assert axis.lines[-1].get_label().endswith("2026/27")


def test_plt_sick_leave_shows_week_53_that_only_the_sick_leave_table_has() -> None:
    weeks = ["52", "53", "1"]
    flu.plt_sick_leave(replace(_season("2026/27", ["52", "1"]), sick_leave=pd.Series(1000.0, index=weeks)))

    ax = plt.gca()
    assert [t.get_text() for t in ax.get_xticklabels()] == weeks
    assert list(ax.lines[0].get_xdata()) == [0, 1, 2]
