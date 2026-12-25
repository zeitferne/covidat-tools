#!/usr/bin/env python3
"""Medicine shortages (BASG): collect counts per day and load the shortage lists."""

import csv
import itertools
import logging
import sys
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import util

logger = logging.getLogger(__name__)

DATADIR = util.DATAROOT / "basg-medicineshortage"
COLLECTDIR = util.COLLECTROOT / "medshort"
COUNTS_FILE = COLLECTDIR / "medshort_ex.csv"


def norm_name(name: pd.Series[str]) -> pd.Series[str]:
    return (
        name.replace(r"\b(\d|,)+\b", "0", regex=True)
        .replace(r"\b\d+([mg])", r"0 \1", regex=True)
        .replace(r"Filmtabletten?", "Tabletten", regex=True)
        .replace(r"(\s|[-\"])+", " ", regex=True)
        .str.strip()
    )


def load_azr() -> pd.DataFrame:
    cachefile = COLLECTDIR / "ASP-Register.csv"
    try:
        azr = pd.read_csv(
            cachefile,
            usecols=[
                "Zulassungsnummer",
                "Name",
                "Verwendung",
            ],
        )
    except FileNotFoundError:
        logger.info("Regenerating ASP-Register cache...")
        srcs = []
        for srcname in sorted(DATADIR.glob("ASP-Register_2*.xlsx")):
            srcs.append(pd.read_excel(srcname, header=0))
        azr = pd.concat(srcs)
        azr.to_csv(cachefile, index=False)
        logger.info("Regenerated cache at %s", cachefile)
    azr["Zulassungsnummer"] = azr["Zulassungsnummer"].str.strip().fillna("")
    azr.drop_duplicates("Zulassungsnummer", keep="last", inplace=True)
    msk = azr["Zulassungsnummer"].str.match("EU/.+[-,]")
    azr0 = azr.loc[msk].copy()
    azr0["Zulassungsnummer"] = azr0["Zulassungsnummer"].str.replace("[-,][^/]+$", "", regex=True, n=1)
    azr["nkey"] = norm_name(azr["Name"])
    azr_m = pd.read_csv(DATADIR / "ASP-Missing.csv", sep=";")
    return pd.concat([azr, azr0, azr_m]).reset_index(drop=True)


def agg_status(s: pd.Series[str]) -> str:
    return (
        "verfügbar"
        if (s == "verfügbar").all()
        else "teilweise verfügbar"
        if "verfügbar" in s.array
        else next(p for p in cat_prio if p in s.array)
    )


cat_prio = [
    "nicht verfügbar",
    "eingeschränkt verfügbar",
    "verfügbar gemäß §4 (1)",
    "teilweise verfügbar",
    "verfügbar",
][::-1]

# Without "verfügbar": Such entries are not shortages
ShortageStatus = pd.CategoricalDtype(cat_prio[1:], ordered=True)


def load_veasp_xml(fname: util.Openable, azr: pd.DataFrame, *, only_statagg: bool) -> pd.DataFrame:
    veasp = pd.read_xml(fname, parser="etree", xpath="./Packungen/Packung")
    veasp.rename(
        columns={"Bezeichnung_Arzneispezialitaet": "Name"},
        inplace=True,
        errors="raise",
    )
    veasp["Zulassungsnummer"] = veasp["Zulassungsnummer"].str.strip()
    veasp = veasp.merge(
        azr[["Zulassungsnummer", "Verwendung"]],
        "left",
        on="Zulassungsnummer",
    )
    msk = pd.isna(veasp["Verwendung"]) & veasp["Zulassungsnummer"].str.match("EU/.+[-,]")
    veasp.loc[msk, "Zulassungsnummer"] = veasp.loc[msk, "Zulassungsnummer"].str.replace(
        "[-,][^/]+$", "", regex=True, n=1
    )
    veasp = veasp.merge(
        azr[["Zulassungsnummer", "Verwendung"]],
        "left",
        on="Zulassungsnummer",
        suffixes=("", "_y"),
    )
    # display(veasp)
    veasp.replace({"Status": "Nicht verfügbar"}, "nicht verfügbar", inplace=True)
    veasp["Verwendung"] = veasp["Verwendung"].combine_first(veasp["Verwendung_y"])
    naveasp = veasp[pd.isna(veasp["Verwendung"])]
    if len(naveasp) > 0:
        raise ValueError(
            str(fname) + ": Not found in AZR: " + naveasp[["Zulassungsnummer", "Name"]].to_csv(sep=";", index=False)
        )
    # veasp.sort_values(["Avail_c"], kind="stable", inplace=True)
    # veasp.drop(columns=["Verwendung_y"], inplace=True)
    try:
        agg: dict[str, str | Callable[..., Any]] = {
            "Name": "first",
            "Status": agg_status,
        }
        if not only_statagg:

            def to_dt(s: pd.Series[str]) -> pd.Series[pd.Timestamp]:
                s = s.str.replace("(?:0204|0024)-", "2024-", regex=True)
                s = s.str.replace("(?:0206)-", "2026-", regex=True)
                s = s.str.replace("(?:0207)-", "2027-", regex=True)
                return pd.to_datetime(s, format="%Y-%m-%d")

            veasp.loc[veasp["Status"] == "verfügbar", "Datum_voraussichtliche_Wiederbelieferung"] = None
            agg |= {
                "Grund": lambda g: " / ".join(g.unique()),
                "Melder": lambda w: " / ".join(w.unique()),
                "Zulassungsinhaber": lambda w: " / ".join(w.unique()),
                "Wirkstoffe": lambda w: pd.unique(np.array(", ".join(w.unique()).split(", "))),
                "Datum_Meldung": lambda s: to_dt(s).min(),
                "Datum_letzte_Aenderung": lambda s: to_dt(s).max(),
                "Beginn_Vertriebseinschraenkung": lambda s: to_dt(s).min(),
                "Datum_voraussichtliche_Wiederbelieferung": lambda s: to_dt(s).min(),
            }
        return (veasp.groupby(["Zulassungsnummer", "Verwendung"]).agg(agg)).reset_index()
    except StopIteration:
        raise ValueError(f"{fname}: Bad status: {veasp['Status'].unique()}") from None


def processfile(dts: set[date], fname: Path, azr: pd.DataFrame, writer: csv.DictWriter[str]) -> None:
    fdate = datetime.strptime(fname.stem.split("_", 1)[1].split(".", 1)[0], "%Y%m%d_%H%M%S").replace(tzinfo=UTC).date()
    if fdate in dts:
        return
    if fname.name.endswith(".xlsx"):
        source_format = "xlsx"
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            data = pd.read_excel(fname, header=0)
        data.rename(
            columns={n: n.strip() for n in data.columns},
            inplace=True,
            errors="raise",
        )
        for c, dt in data.dtypes.items():
            if dt == "object":
                # print("s", c, dt)
                data[c] = data[c].str.strip()
        data["Status"] = data["Status"].str.rstrip("*")
        # data = data.query("Status != 'verfügbar'")
        # print(data.dtypes)
        data.loc[
            data["PZN wieder verfügbarer Packungen"].astype(bool)
            & ~pd.isna(data["PZN wieder verfügbarer Packungen"])
            & (data["Status"] != "verfügbar"),
            "Status",
        ] = "teilweise verfügbar"
        data.loc[
            (
                ~data["PZN eingeschränkt verfügbarer Packungen"].astype(bool)
                | pd.isna(data["PZN eingeschränkt verfügbarer Packungen"])
            )
            & (data["Status"] == "eingeschränkt verfügbar"),
            "Status",
        ] = "teilweise verfügbar"
    else:
        source_format = "xml"
        data = load_veasp_xml(fname, azr, only_statagg=True)

    for usage, data_u in data.groupby("Verwendung"):
        for avail, data_uv in data_u.groupby("Status"):
            # if avail == 'verfügbar':
            #    print(fname)
            #    print(data_uv)
            #    input("...")
            writer.writerow(
                {
                    "Datum": fdate.isoformat(),
                    "Usage": usage,
                    "Availability": avail,
                    "N": len(data_uv),
                    "SourceFormat": source_format,
                }
            )
    dts.add(fdate)


def collectshortage_ex(dirname: util.Openable, outname: util.Openable) -> None:
    azr = load_azr()
    dts: set[date] = set()
    with open(outname, "w", encoding="utf-8", newline="\n") as outfile:
        writer = csv.DictWriter(
            outfile,
            ("Datum", "Usage", "Availability", "N", "SourceFormat"),
            delimiter=";",
        )
        writer.writeheader()
        searchpath = Path(dirname)
        # Only the first file for a date is used: Prefer XML. Don't sort both together, as Path order is OS-dependent.
        for fname in itertools.chain(
            sorted(searchpath.glob("VertriebseinschraenkungenASP_*_*.xml")),
            sorted(searchpath.glob("Vertriebseinschraenkungen_*_*.xlsx")),
        ):
            try:
                processfile(dts, fname, azr, writer)
            except Exception:
                traceback.print_exc()
                print(
                    "The previous exception occurred during processing of",
                    fname,
                    file=sys.stderr,
                    flush=True,
                )


def load_human_counts() -> pd.DataFrame:
    """Load the number of limited human medicines per day and status, as collected by `main`."""
    counts = pd.read_csv(COUNTS_FILE, encoding="utf-8", sep=";").query(
        "Datum >= '2022-12-01' and (SourceFormat == 'xml' or Datum <= '2023-06-25')"
    )
    # display(counts.query("Availability == 'verfügbar'"))
    counts = counts.query("Availability != 'verfügbar' and Usage == 'Human'").copy()
    counts["Datum"] = pd.to_datetime(counts["Datum"], format="%Y-%m-%d")
    # counts["Datum_n"] = matplotlib.dates.date2num(counts["Datum"])
    counts["Availability"] = counts["Availability"].astype(ShortageStatus)
    counts.sort_values(["Availability"], kind="stable", inplace=True, ascending=False)
    counts.sort_values(["Datum"], kind="stable", inplace=True, ascending=True)
    return counts.reset_index(drop=True)


@dataclass(frozen=True, kw_only=True)
class ShortageList:
    """All limited medicines at one point in time."""

    date: datetime
    data: pd.DataFrame


def load_newest_lists(n: int) -> list[ShortageList]:
    """Load the newest `n` lists, newest first. Lists that cannot be loaded are skipped."""
    azr = load_azr()
    result: list[ShortageList] = []
    for fname in sorted(DATADIR.glob("VertriebseinschraenkungenASP_*_*.xml"), reverse=True):
        if len(result) == n:
            break
        try:
            data = load_veasp_xml(fname, azr, only_statagg=False)
        except Exception as exc:
            logger.warning("%s: %r", fname.name, exc)
            continue
        data["Status"] = data["Status"].astype(ShortageStatus)
        result.append(ShortageList(date=util.fdate_from_fname(fname).astimezone(util.TZ_AT), data=data))
    if len(result) < n:
        raise ValueError(f"Only {len(result)} of {n} lists could be loaded")
    return result


def main() -> None:
    COLLECTDIR.mkdir(parents=True, exist_ok=True)
    collectshortage_ex(DATADIR, COUNTS_FILE)


if __name__ == "__main__":
    main()
