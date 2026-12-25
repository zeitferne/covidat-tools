"""Sick leave (monthly reports of the social insurance): collect all reports into one table and load it."""

import re
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

from . import util
from .covdata import add_sum_rows


def _ks_colnames(sfx: str) -> list[str]:
    return [c + sfx for c in KS_BASECOLS]


KS_BASECOLS = ["insured", "cases", "cases_p1000", "active_end", "active_end_p1000"]
KS_COLNAMES = ["id", "insurer", *_ks_colnames("-ArbeiterInnen"), *_ks_colnames("-Angestellte")]
KS_FNAME_RE = re.compile(r"Mb_(\d\d)(\d\d)")

SVDIRNAME = "sozialversicherung-monatsberichte"
COLLECTDIR = util.COLLECTROOT / SVDIRNAME
KS_FILE = COLLECTDIR / "ks_all.csv"

# Last month of a season. The "jun_*" columns are relative to it.
KS_ANCHOR_MONTH = 6
KS_ANCHOR_MONTH_NAME = "JUN"


def load_report(pth: Path) -> pd.DataFrame:
    m = KS_FNAME_RE.fullmatch(pth.stem)
    if not m:
        raise ValueError("Unexpected filename stem: '" + pth.stem + "' in: " + str(pth))
    year = 2000 + int(m.group(1))
    month = int(m.group(2))

    ks = pd.read_excel(
        pth,
        sheet_name="Tab16",
        skiprows=9,
        header=None,
        names=KS_COLNAMES,
    )

    ks.dropna(thresh=3, inplace=True)
    if pd.isna(ks["insurer"].iloc[0]):
        raise ValueError("Missing insurer")
    na_ids = ks["id"].map(pd.isna)
    if na_ids.any():
        if na_ids.all() and len(ks) == 24:  # noqa: PLR2004
            ks["id"] = np.arange(1, len(ks) + 1)
        else:
            raise ValueError("Missing id")
    ks["date"] = (ks["id"] % 2).map(lambda odd: pd.Period(year=year if odd else year - 1, month=month, freq="M"))
    return ks


def collect_ks() -> pd.DataFrame:
    svdir = util.DATAROOT / SVDIRNAME
    # Sort, since glob order is arbitrary and drop_duplicates below must keep the newest report's values.
    pths = sorted(chain(svdir.glob("Mb_????.xls*"), svdir.glob("Monatsbericht_????.xlsx")))
    ks = pd.concat([load_report(pth) for pth in pths])
    ks.replace(
        {"insurer": "I n s g e s a m t|insgesamt|ASVG-Krankenkassen"},
        "Insgesamt",
        regex=True,
        inplace=True,
    )
    ks.replace(
        {"insurer": r"VA f\. Eisenb\.u\.Bergbau|Abteilung A"},
        "VA f. Eisenb.u.Bergbau Abteilung A",
        regex=True,
        inplace=True,
    )
    # ks["insurer"].replace("Gebietskrankenkassen", "Österr. Gesundheitskasse", inplace=True)

    # Comment next line out to represent the time series break
    ks["insurer"] = ks["insurer"].str.removeprefix("GKK ")
    ks["insurer"] = ks["insurer"].str.strip()
    ks.ffill(inplace=True, limit=1)
    # display(ks)
    ks = pd.wide_to_long(
        ks,
        KS_BASECOLS,
        ["id", "date", "insurer"],
        "employment",
        sep="-",
        suffix="(ArbeiterInnen|Angestellte)",
    ).reset_index()
    mask = np.round(ks["cases"] / ks["insured"] * 1000) != ks["cases_p1000"]
    if mask.any():
        raise ValueError("Mismatch of cases_p1000 at " + ks.loc[mask].to_csv(sep=";"))
    mask = np.round(ks["active_end"] / ks["insured"] * 1000) != ks["active_end_p1000"]
    if mask.any():
        raise ValueError("Mismatch of active_end_p1000 at " + ks.loc[mask].to_csv(sep=";"))
    ks.drop(columns=["id", "cases_p1000", "active_end_p1000"], inplace=True)
    for c in KS_BASECOLS:
        if c in ("cases_p1000", "active_end_p1000"):
            continue
        ks[c] = ks[c].astype(int)
    ks.drop_duplicates(
        # Comment the next line to see
        # (a) corrections in 2020 08-10 totals,
        # (b) some changes through ÖGKK -> ÖGK
        subset=["date", "insurer", "employment"],
        keep="last",
        inplace=True,
    )
    ks.set_index(["date", "insurer", "employment"], inplace=True, verify_integrity=True)
    return ks.sort_index()


def load_ks() -> pd.DataFrame:
    """Load the table collected by `main`, with totals over all employment types and derived columns."""
    ks = pd.read_csv(
        KS_FILE,
        sep=";",
        encoding="utf-8",
        dtype={"date": pd.PeriodDtype("M")},
        index_col=["date", "insurer", "employment"],
    )
    months = pd.PeriodIndex(ks.index.get_level_values("date"))
    ks["jun_year"] = months.asfreq("Y-" + KS_ANCHOR_MONTH_NAME).year - 1
    if KS_ANCHOR_MONTH == 12:  # noqa: PLR2004
        ks["jun_year_l"] = (ks["jun_year"] + 1).astype(str)
    else:
        ks["jun_year_l"] = ks["jun_year"].astype(str) + "/" + ((ks["jun_year"] + 1) % 100).astype(str)
    ks["jun_month"] = (months.month - 1 + (12 - KS_ANCHOR_MONTH)) % 12 + 1
    ks["cases_n"] = ks["cases"] / months.days_in_month * 30
    ks["m_start"] = months.start_time

    # ks["qyear"] = ks["qdate"].dt.qyear
    ks = add_sum_rows(
        ks,
        "employment",
        "Insgesamt",
        {
            "insured": "sum",
            "cases": "sum",
            "cases_n": "sum",
            "active_end": "sum",
            "jun_year": "first",
            "jun_year_l": "first",
            "jun_month": "first",
            "m_start": "first",
        },
    )

    ks["active_end_pp"] = ks["active_end"] / ks["insured"]
    ks["cases_pp_n30"] = ks["cases_n"] / ks["insured"]
    ks["cases_pp_raw"] = ks["cases"] / ks["insured"]
    # ks_s["cases_pp_n30"] = ks_s["cases_n"] / ks_s["insured"]
    # ks_s["active_end_pp"] = ks_s["active_end"] / ks_s["insured"]
    # ks["m_start"] = ks0["date"].dt.start_time
    # display(ks_s.query("insurer == 'Insgesamt' and employment != 'angest'")[["jun_year", "month"]])
    return ks


def main() -> None:
    data = collect_ks()
    COLLECTDIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(KS_FILE, sep=";", encoding="utf-8")


if __name__ == "__main__":
    main()
