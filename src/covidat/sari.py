"""Hospital admissions with severe acute respiratory infections (SARI): load all published reports.

The tables ("hist") contain every report: `FileDate` is when it was published, `Datum` the week of admission.
"""

import logging
from datetime import timedelta
from typing import cast

import numpy as np
import pandas as pd

from .covdata import count_workdays_before_report, loadall_csv, sum_rows
from .workdays import AustrianHolidays

logger = logging.getLogger(__name__)

DIAGNOSES = ["COVID", "Influenza", "RSV", "Pneumokokken", "Sonstige"]

# Period that is shown and used for estimates. The same everywhere, so that estimates do not differ between plots.
NDAYS = 500

# First reports in which diagnoses are grouped differently, and the affected columns. All weeks are changed, not only
# new ones, so older reports are not comparable. See the changelog at https://sari-dashboard.at/en/opendata
_DEFINITION_CHANGES = [
    # Pneumokokken were part of Sonstige
    (pd.Timestamp("2025-04-08", tz="UTC"), {"Pneumokokken", "Sonstige"}),
    # J09 (zoonotic or pandemic influenza) was part of Sonstige. Changed in February with v202602, but we used v202307
    # until June.
    (pd.Timestamp("2026-06-30", tz="UTC"), {"Influenza", "Sonstige"}),
]

# European standard population 2013 by the lowest age of the groups in the data. Statistik Austria seems to use it
# too: With it, the rates in `deaths` can be calculated from the counts by age, with a mean difference of 1%.
_STANDARD_POPULATION = pd.Series(
    {0: 5_000, 5: 11_000, 15: 17_500, 30: 20_500, 45: 20_500, 60: 11_500, 70: 9_000, 80: 5_000}
)

_REN_COMMON = {
    "STATION": "Station",
    "AUFNAHMEN": "Aufnahmen",
    "INFLUENZA": "Influenza",
    "PNEUMOKOKKEN": "Pneumokokken",
    "SONSTIGE": "Sonstige",
}

_USUAL_WEEKDAY = 1  # Tuesday
_USUAL_WORKDAYS = 1  # Monday


def _normalize_common(sari: pd.DataFrame, blcol: str) -> pd.DataFrame:
    sari = sari.copy().reset_index()
    sari.loc[~pd.isna(sari["JAHR"]), "KW"] = (
        sari["KW"].astype(str) + ". KW " + sari.loc[~pd.isna(sari["JAHR"]), "JAHR"].astype(int).astype(str)
    )
    sari["Datum"] = pd.to_datetime(sari["KW"] + " 1", format="%V. KW %G %u")  # .dt.to_period("W")
    last_mdate = None
    frames = []
    for _, grp in sari.groupby("FileDate", as_index=False, sort=False):
        mdate = grp["Datum"].max()
        if last_mdate is None or last_mdate < mdate:
            last_mdate = mdate
            frames.append(grp)
    sari = pd.concat(frames)

    sari["Bundesland"] = sari[blcol].map(
        {
            "BGL": "Burgenland",
            "KTN": "Kärnten",
            "NÖ": "Niederösterreich",
            "OÖ": "Oberösterreich",
            "SBG": "Salzburg",
            "ST": "Steiermark",
            "T": "Tirol",
            "V": "Vorarlberg",
            "W": "Wien",
        }
    )
    assert not pd.isna(sari["Bundesland"]).any()

    sari.rename(columns=_REN_COMMON, errors="raise", inplace=True)
    return sari


def load_by_hospital() -> pd.DataFrame:
    """Load admissions by location of the hospital."""
    sari = loadall_csv("sari/SARI_Region_Krankenanstalt_v202*_*_*.csv", min_distance=timedelta(2))
    sari = _normalize_common(sari, "BUNDESLAND")
    sari.set_index(["FileDate", "Datum", "Bundesland", "Station"], inplace=True, verify_integrity=True)
    sari.sort_index(inplace=True)
    return sari


def load_by_patient() -> pd.DataFrame:
    """Load admissions by residence, age and sex of the patient."""
    sari = loadall_csv("sari/SARI_Wohnregion_Patient_v202*_*_*.csv", min_distance=timedelta(2))
    sari = _normalize_common(sari, "WOHNORT")

    sari.rename(
        columns={
            "GESCHLECHT": "Geschlecht",
            "ALTERSGRUPPE": "Altersgruppe",
            "BEV_ZAHL": "AnzEinwohner",
        },
        errors="raise",
        inplace=True,
    )

    sari["AgeFrom"] = sari["Altersgruppe"].map(
        {"0 - 4": 0, "5 - 14": 5, "15 - 29": 15, "30 - 44": 30, "45 - 59": 45, "60 - 69": 60, "70 - 79": 70, "80+": 80}
    )
    assert np.isfinite(sari["AgeFrom"]).all()
    sari.set_index(
        ["FileDate", "Datum", "Bundesland", "Station", "AgeFrom", "Geschlecht"],
        inplace=True,
        verify_integrity=True,
    )
    sari.sort_index(inplace=True)
    return sum_rows(
        sari,
        "Station",
        "alle",
        {k: "sum" if k not in ("AnzEinwohner", "Altersgruppe") else "first" for k in sari.columns},
    ).reset_index("Station", drop=True)


def standardize_by_age(by_patient: pd.DataFrame, column: str) -> pd.DataFrame:
    """Get age-standardized rates per 100,000 inhabitants, by report and week, with one column per state.

    All reports use the population from the newest one. Otherwise, `calc_esti` would mistake its yearly update for
    late reports.
    """
    last = last_report(by_patient).droplevel("FileDate")
    population = last.groupby(["Datum", "Bundesland", "AgeFrom"])["AnzEinwohner"].sum().unstack("AgeFrom")
    weights = _STANDARD_POPULATION / _STANDARD_POPULATION.sum() * 100_000 / population
    counts = by_patient.groupby(["FileDate", "Datum", "Bundesland", "AgeFrom"])[column].sum().unstack("AgeFrom")
    rates = counts * weights.reindex(counts.index.droplevel("FileDate")).set_axis(counts.index)
    return rates.sum(axis="columns", skipna=False).unstack("Bundesland")


def definition_changes(column: str) -> list[pd.Timestamp]:
    """Get when the definition of the column (or of any in a sum like "COVID+Influenza") changed, for `calc_esti`."""
    return [date for date, affected in _DEFINITION_CHANGES if affected.intersection(column.split("+"))]


def last_report_date(hist: pd.DataFrame) -> pd.Timestamp:
    return cast(pd.Timestamp, hist.index.get_level_values("FileDate").max())


def last_report(hist: pd.DataFrame) -> pd.DataFrame:
    return cast(pd.DataFrame, hist.xs(last_report_date(hist), level="FileDate", drop_level=False))


def stamp(hist: pd.DataFrame) -> str:
    return "Stand " + last_report_date(hist).strftime("%d.%m.%y")


def warn_on_unusual_report_date(hist: pd.DataFrame) -> None:
    """Warn if estimates from the last report are less reliable because of its date or holidays.

    It is usually from a Tuesday, after one working day since the end of the newest week. If so, warn if there was a
    holiday on Thursday or Friday of that week, as less was reported until then in most such cases, see TODO.md.
    """
    fdate = last_report_date(hist)
    newest_week = last_report(hist).index.get_level_values("Datum").max()
    (workdays,) = count_workdays_before_report(pd.DatetimeIndex([fdate]), pd.DatetimeIndex([newest_week]))
    if workdays == _USUAL_WORKDAYS and fdate.weekday() == _USUAL_WEEKDAY:
        holidays = AustrianHolidays().holidays(newest_week + timedelta(3), newest_week + timedelta(4), return_name=True)
        if len(holidays):
            logger.warning(
                "Feiertag am Donnerstag oder Freitag der letzten Woche im SARI-%s (%s): "
                "Schätzungen für diese Woche sind vermutlich etwas zu niedrig!",
                stamp(hist),
                ", ".join(f"{name} am {date:%d.%m.}" for date, name in holidays.items()),
            )
        return
    if workdays == 0:
        consequence = "Schätzungen beruhen auf wenigen vergleichbaren Berichten und sind sehr unsicher!"
    elif workdays > _USUAL_WORKDAYS:
        consequence = "Schätzungen sind vermutlich etwas zu hoch!"
    else:
        consequence = "Schätzungen sind evtl. ungenauer, da es kaum vergleichbare Berichte gibt!"
    logger.warning(
        "Aktueller SARI-%s vom %s (üblich: Dienstag), %d Arbeitstag(e) nach Ende der letzten Woche (üblich: %d): %s",
        stamp(hist),
        fdate.strftime("%A"),
        workdays,
        _USUAL_WORKDAYS,
        consequence,
    )


def limit_dates(hist: pd.DataFrame, idxname: str = "Datum", days: int = NDAYS) -> pd.DataFrame:
    dates = hist.index.get_level_values(idxname)
    return cast(pd.DataFrame, hist[dates > dates.max() - timedelta(days)])
