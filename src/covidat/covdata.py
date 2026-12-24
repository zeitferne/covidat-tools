from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast

import numpy as np
import pandas as pd

from .util import COLLECTROOT, DATAROOT, fdate_from_fname

AGES_DATE_FMT = "%d.%m.%Y"
HMS_TIME = "%H:%M:%S"
AGES_TIME_FMT = f"{AGES_DATE_FMT} {HMS_TIME}"
ISO_DATE_FMT = "%Y-%m-%d"
ISO_SP_TIME_FMT = f"{ISO_DATE_FMT} {HMS_TIME}"
ISO_TIME_FMT = f"{ISO_DATE_FMT}T{HMS_TIME}"
ISO_TIME_TZ_FMT = f"{ISO_TIME_FMT}%z"


def loadall_csv(fname_glob: str, *, min_distance: timedelta = timedelta(0)) -> pd.DataFrame:
    frames = []
    prev_fdate: datetime | None = None
    for p in sorted(DATAROOT.glob(fname_glob), reverse=True):
        fdate = fdate_from_fname(p)
        if prev_fdate is None or prev_fdate - fdate >= min_distance:
            frames.append(pd.read_csv(p, sep=";").assign(FileDate=fdate))
        prev_fdate = fdate
    return pd.concat(
        frames[::-1],
    )


def load_ww_blverlauf() -> pd.DataFrame:
    blverlauf = pd.read_csv(
        COLLECTROOT / "covid/abwassermonitoring/blverlauf_all.csv.xz", sep=";", parse_dates=["FileDate", "Datum"]
    )
    blverlauf.rename(columns={"name": "Bundesland"}, inplace=True, errors="raise")
    return blverlauf


def first_filedate(df: pd.DataFrame, catcols: list[str]) -> pd.DataFrame:
    return df.sort_values("FileDate", kind="stable").groupby(["Datum", *catcols]).first()


def add_date(df: pd.DataFrame, colname: str, format: str | None = None) -> pd.DataFrame:
    df["Datum"] = pd.to_datetime(df[colname], dayfirst=True, format=format, exact=format is not None)
    if colname != "Datum":
        df.drop(columns=colname, inplace=True)
    return df


def norm_df(df: pd.DataFrame, *, datecol: str, format: str | None = None) -> pd.DataFrame:
    add_date(df, datecol, format=format)
    return df


def shorten_bezname(bezname: str, *, soft: bool = False) -> str:
    result = (
        bezname.replace("Sankt Johann im Pongau", "Pongau")
        .replace(" an der ", "/")
        .replace(" am ", "/")
        .replace(" im ", "/")
        .replace("Sankt ", "St. ")
        .replace(" Stadt", "")
        .replace("Wiener ", "Wr. ")
    )
    if not soft or not result.startswith("Salzburg"):
        result = result.replace("(Stadt)", "")
    if not soft:
        result = (
            result.replace("-Stadt", "")
            .replace("stadt", "st.")
            .replace("dorf", "df.")
            .replace("-Land", "-L")  # Landeck must not become Leck
            .replace(" Land", " L")
            .replace("(Land)", " L")
            .replace("Umgebung", "U")
            .replace("Südoststeiermark", "SO-Stmk.")
            .replace("Bruck-Mürzzuschlag", "Bruck-Mzz.")
            .replace("Hartberg-Fürstenfeld", "Hartb.-Ff.")
            .replace("Innsbruck", "Ibk.")
            .replace("Deutschlandsberg", "DE-berg")
            .replace("Waidhofen", "Waidh.")
        )
    return result.strip()


SHORTNAME_BY_BUNDESLAND = {
    "Burgenland": "B",
    "Kärnten": "K",
    "Niederösterreich": "N",
    "Oberösterreich": "O",
    "Salzburg": "Sa",
    "Steiermark": "St",
    "Tirol": "T",
    "Vorarlberg": "V",
    "Wien": "W",
    "Österreich": "A",
}

SHORTNAME2_BY_BUNDESLAND = {
    "Burgenland": "Bgld.",
    "Kärnten": "Ktn.",
    "Niederösterreich": "NÖ",
    "Oberösterreich": "OÖ",
    "Salzburg": "Sbg.",
    "Steiermark": "Stmk.",
    "Tirol": "Tirol",
    "Vorarlberg": "Vbg.",
    "Wien": "Wien",
    "Österreich": "AUT",
}


@dataclass(frozen=True, kw_only=True)
class EstiInfo:
    change_single: pd.DataFrame
    change_agg: pd.DataFrame
    change_agg_cum: pd.DataFrame
    change_agg_inner_cum: pd.DataFrame
    change_compl: pd.DataFrame
    esti_len: int


def calc_esti(sariat_s: pd.Series, *, local_esti: bool = False) -> EstiInfo:
    # display(sariat)
    pltcol = sariat_s.name
    sariat = sariat_s.to_frame()
    sariat["age"] = (
        sariat.index.get_level_values("FileDate")
        - cast(pd.DatetimeIndex, sariat.index.get_level_values("Datum")).tz_localize("Europe/Vienna").tz_convert(UTC)
        - timedelta(7)
    )
    # sariat["weekno"] = (sariat.index.get_level_values("Datum") - sariat.index.unique("Datum").min()) // timedelta(7)
    sariat["i_age"] = cast("pd.Series[pd.Timedelta]", sariat["age"]) // timedelta(7)

    min_prev_val_for_esti = 15
    sariat_last = (
        sariat.xs(sariat.index.unique("FileDate").max(), level="FileDate")
        .query("i_age >= 10")[pltcol]
        .loc[lambda v: v > min_prev_val_for_esti]
    )

    # display(sariat)

    sariat = pd.merge_asof(
        sariat,
        sariat[pltcol].rename("prev_report"),
        on="FileDate",
        by="Datum",
        allow_exact_matches=False,
    )
    sariat = sariat.merge(sariat_last.rename("last_report"), on="Datum", how="left")
    sariat.set_index(["i_age", "Datum"], inplace=True, verify_integrity=True)
    # breakpoint()
    # display(sariat)
    min_val_for_change = 3
    sariat["change_rel"] = (
        sariat.where((sariat[pltcol] >= min_val_for_change) & (sariat["prev_report"] >= min_val_for_change))[pltcol]
        / sariat["prev_report"]
    ).shift(1)
    sariat["change_rel"] = sariat["change_rel"].where(np.isfinite(sariat["change_rel"]))
    sariat["change_rel_cum"] = sariat.groupby(["FileDate"])["change_rel"].transform(lambda s: s.cumprod()[::-1])
    sariat["change_compl"] = sariat["last_report"] / sariat[pltcol]
    # display(sariat)

    change_rel_r = (
        sariat.loc[np.isfinite(sariat["change_rel"])]
        .groupby("i_age")["change_rel"]
        .agg(["min", "max", "median"])
        .sort_index()
    )
    esti_len = 10
    change_cum_r = change_rel_r[::-1].cumprod().sort_index().loc[:esti_len]

    change_cum_inner_r = (
        sariat.loc[np.isfinite(sariat["change_rel_cum"])]
        .groupby("i_age")["change_rel_cum"]
        .agg(["min", "max", "median"])
        .sort_index()
    )

    change_compl = (
        sariat.groupby("i_age")["change_compl"].agg(["min", "max", "median", "count"]).query("count >= 3").sort_index()
    )

    sariat.sort_index(inplace=True)

    if local_esti:
        # Reporting factors using “local” real-time data ("conservative estimate")
        # Equation (8) in Section 3.2 "Estimating reporting factors"from:
        #
        # Beesley LJ, Osthus D, Del Valle SY (2022)
        # Addressing delayed case reporting in infectious disease forecast modeling.
        # PLoS Comput Biol 18(6): e1010115.
        # https://doi.org/10.1371/journal.pcbi.1010115

        # Notation translation: t=date (week), d=i_age (lag)
        compl_after_weeks = 8  # K

        values = sariat[pltcol]

        def calc_local_esti(date: pd.Timestamp, i_age: int) -> float:
            fromdate = date - compl_after_weeks * timedelta(7)
            todate = date - (i_age + 1) * timedelta(7)
            daterng = pd.date_range(fromdate, todate, freq="W-MON")
            # print(f"{date=} {i_age=} {fromdate=} {todate=}")
            older = values.loc[pd.IndexSlice[i_age, fromdate:todate]]

            if older.sum() == 0 or len(older) != len(daterng):
                # print("short", older)
                return np.nan
            ages = date - daterng  # type: ignore[operator]  # Missing in pandas-stubs
            newidxs = list(zip(ages // pd.Timedelta(7, "D"), daterng, strict=True))
            # print(f"{newidxs=}")
            try:
                newer = values.loc[newidxs]
            except KeyError:
                return np.nan  # TODO: There might be something broken with the indexes in case of gaps
            if len(newer) != len(daterng):
                return np.nan
            # display(older.rename("older"), newer.rename("newer"))
            return float(newer.sum() / older.sum())

        # sariat.set_index(["i_age", "Datum"], inplace=True, verify_integrity=True)
        # display(sariat)
        for i_age in range(compl_after_weeks):
            sariat.loc[i_age, "change_loc"] = (
                sariat.loc[i_age].index.get_level_values("Datum").map(lambda dt: calc_local_esti(dt, i_age))  # noqa: B023
            )

    return EstiInfo(
        change_single=sariat,
        change_agg=change_rel_r,
        change_agg_cum=change_cum_r,
        change_agg_inner_cum=change_cum_inner_r,
        change_compl=change_compl,
        esti_len=esti_len,
    )
