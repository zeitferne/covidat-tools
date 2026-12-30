import io
import json
import logging
import tomllib
import urllib.response
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from covidat import dldata

with open(Path(__file__).parents[1] / "dldata.toml", "rb") as cfgfile:
    CONFIG = tomllib.load(cfgfile)

# Downloads a new version (day of the modification date, content), and returns the names of all versions
Download = Callable[[int, str], list[str]]


def configured_rules(url_part: str) -> dict[str, str]:
    (dlset,) = (s for s in CONFIG["dlsets"] if any(url_part in u for u in s.get("urls", ())))
    rules = {k: v for k, v in dlset.items() if k.startswith("compare_")}
    assert rules
    return rules


def make_plotly(chart_id: str, value: int = 1) -> str:
    return json.dumps(
        {
            "visdat": {chart_id: ["function () ", "plotlyVisDat"]},
            "cur_data": chart_id,
            "attrs": {chart_id: {"mode": "lines"}, chart_id + ".1": {"x": ["2026-12-21"], "y": [value]}},
            "data": [{"x": ["2026-12-21"], "y": [value]}],
        },
        separators=(",", ":"),
    )


def make_page(asset_version: int, value: int = 1) -> str:
    return (
        f'<html><head><script src="/chart.js?{asset_version}"></script></head>\n<body><nav>{asset_version}</nav>\n'
        f'<main id="content">\n<p>{value}</p>\n</main>\n<footer>{asset_version}</footer></body></html>\n'
    )


@pytest.fixture
def make_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Download]:
    monkeypatch.setattr(dldata, "DATAROOT", tmp_path)

    def make(**options: Any) -> Download:
        def download(day: int, content: str) -> list[str]:
            headers = Message()
            headers["Last-Modified"] = f"Tue, {day:02} Dec 2026 09:00:00 GMT"
            resp = urllib.response.addinfourl(io.BytesIO(content.encode()), headers, "", 200)
            monkeypatch.setattr(dldata, "dl_with_header_cache", lambda *_args, **_kwargs: (True, resp, None))
            dldata.execute_dlset(
                {"urls": ["https://example.org/file.txt"], "dir": "x", **options},
                {},
                only_archivable=False,
                only_enabled=False,
                tag_map={},
                dry_run=False,
            )
            assert not list(tmp_path.glob("x/*.tmp"))
            return sorted(p.name for p in tmp_path.glob("x/file_2026*"))

        return download

    return make


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize(
    ("url_part", "make_content", "versions"),
    [
        ("sarscov2_development", make_plotly, ("4fadf3b455f3", "2570461d917f71", "257046fd695ac")),
        ("coronavirus", make_page, (1797341955, 1797857493, 1797857999)),
        ("grippe", make_page, (1797341955, 1797857493, 1797857999)),
    ],
)
def test_ignores_configured_noise(
    make_download: Callable[..., Download],
    tmp_path: Path,
    url_part: str,
    make_content: Callable[..., str],
    versions: tuple[Any, ...],
    *,
    compress: bool,
) -> None:
    download = make_download(**configured_rules(url_part), compress=compress)
    first = download(1, make_content(versions[0]))
    assert len(first) == 1
    assert download(2, make_content(versions[1])) == first
    (latest,) = tmp_path.glob("x/file_latest*")
    assert latest.readlink().name == first[0]

    both = download(3, make_content(versions[2], value=2))
    assert len(both) == 2
    assert latest.readlink().name == both[1]


def test_saves_unmodified_data(make_download: Callable[..., Download], tmp_path: Path) -> None:
    content = make_plotly("2570461d917f71")
    make_download(**configured_rules("sarscov2_development"))(1, content)
    assert (tmp_path / "x/file_latest.txt").read_text() == content


@pytest.mark.parametrize(
    "rule",
    [
        {"compare_ignore_value_regex": "id=(.*)"},
        {"compare_only_regex": "<main>"},
    ],
    ids=["no value", "no section"],
)
def test_no_match_compares_everything(
    make_download: Callable[..., Download], caplog: pytest.LogCaptureFixture, rule: dict[str, str]
) -> None:
    download = make_download(**rule)
    download(1, "a")
    with caplog.at_level(logging.WARNING):
        assert len(download(2, "a")) == 1
        assert len(download(3, "b")) == 2
    assert next(iter(rule)) in caplog.text


def test_ignored_value_needs_one_group(make_download: Callable[..., Download]) -> None:
    with pytest.raises(ValueError, match="exactly one group"):
        make_download(compare_ignore_value_regex="id=.*")(1, "a")


def test_without_regex_compares_everything(make_download: Callable[..., Download]) -> None:
    download = make_download()
    download(1, make_page(1))
    assert len(download(2, make_page(1))) == 1
    assert len(download(3, make_page(2))) == 2
