from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from statistics import NormalDist
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from .util import DATAROOT, fdate_from_fname
from .workdays import count_workdays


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


def sum_rows(df: pd.DataFrame, cname: str, csval: str | int, agg: str | dict[str, str] = "sum") -> pd.DataFrame:
    dfsum = df.groupby(level=[n for n in df.index.names if n != cname], sort=False).agg(agg)
    dfsum[cname] = csval
    dfsum.set_index(cname, append=True, inplace=True, verify_integrity=True)
    return dfsum.reorder_levels(cast(list[str], df.index.names))


def add_sum_rows(df: pd.DataFrame, cname: str, csval: str | int, agg: str | dict[str, str] = "sum") -> pd.DataFrame:
    return pd.concat([df, sum_rows(df, cname, csval, agg)])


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


# It only matters for this many of the newest weeks whether there was a working day before the report
_N_WEEKS_AFFECTED_BY_WORKDAYS = 2
_MIN_REPORTS_FOR_FACTORS = 3


@dataclass(frozen=True, kw_only=True)
class EstiInfo:
    """Correction factors by age, see `calc_esti`. A new factor is expected between low and high with 90%.

    Ages with too few comparable reports have no factors.
    """

    change_single: pd.DataFrame
    change_agg: pd.DataFrame
    change_agg_cum: pd.DataFrame
    change_agg_inner_cum: pd.DataFrame
    change_compl: pd.DataFrame
    esti_len: int


def count_workdays_before_report(fdates: pd.DatetimeIndex, newest_weeks: pd.DatetimeIndex) -> npt.NDArray[np.int64]:
    """Count the working days between the end of the newest reported week (given by its Monday) and the report."""
    return count_workdays(newest_weeks + timedelta(7), fdates.tz_convert("Europe/Vienna").tz_localize(None))


def _t_quantile(p: float, df: pd.Series[int]) -> pd.Series[float]:
    """Approximate the quantile of Student's t distribution, for p = 0.95 it is 1% too low with df = 2, else better.

    See Abramowitz & Stegun, Handbook of Mathematical Functions, 26.7.5. This avoids depending on SciPy.
    """
    z = NormalDist().inv_cdf(p)
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def _summarize_factors(sariat: pd.DataFrame, col: str) -> pd.DataFrame:
    """Get the median by age, and the 90% prediction interval if factors have a log-normal distribution.

    Unlike quantiles of the factors, the interval gets wider if there are only few of them.
    """
    factors = sariat[col].groupby("i_age")
    count = factors.count().loc[lambda n: n >= _MIN_REPORTS_FOR_FACTORS].sort_index()
    logs = np.log(sariat[col]).groupby("i_age")
    center = logs.mean()[count.index]
    margin = _t_quantile(0.95, count - 1) * logs.std()[count.index] * np.sqrt(1 + 1 / count)
    return pd.DataFrame(
        {
            "low": np.exp(center - margin),
            "median": factors.median()[count.index],
            "high": np.exp(center + margin),
            "count": count,
        }
    )


def _calc_final_factors(sariat: pd.DataFrame, is_recent: pd.Series[bool]) -> pd.DataFrame:
    """Summarize `change_compl` by age, using only recent reports that are comparable with the newest one.

    Without any working day before the report, much less is known about the newest weeks. As such reports are rare,
    older ones are used too. If there are still too few, there is no factor, because it would be far too low.
    """
    no_workday = sariat["workdays"] == 0
    is_affected = sariat.index.get_level_values("i_age") < _N_WEEKS_AFFECTED_BY_WORKDAYS
    if no_workday[sariat["FileDate"] == sariat["FileDate"].max()].any():
        is_comparable = no_workday.where(is_affected, is_recent)
    else:
        is_comparable = is_recent & ~(no_workday & is_affected)
    return _summarize_factors(sariat.loc[is_comparable], "change_compl")


def calc_esti(
    sariat_s: pd.Series,
    *,
    days: int | None = None,
    local_esti: bool = False,
    definition_changes: Sequence[pd.Timestamp] = (),
) -> EstiInfo:
    """Calculate by which factors reported values still change, depending on their age.

    Only the weeks of the last `days` are used and returned. Nevertheless, pass all reports, as older ones are
    needed if there was no working day before the newest report.

    `definition_changes` are the times since when reports use a different definition, also for older weeks. Reports are
    only compared with others that use the same one.
    """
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

    fdates = sariat.index.get_level_values("FileDate")
    sariat["definition"] = sum((fdates >= date).astype(int) for date in definition_changes)

    newest_weeks = pd.Series(sariat.index.get_level_values("Datum"), index=sariat.index).groupby("FileDate").max()
    workdays = count_workdays_before_report(cast(pd.DatetimeIndex, newest_weeks.index), pd.DatetimeIndex(newest_weeks))
    sariat["workdays"] = fdates.map(dict(zip(newest_weeks.index, workdays, strict=True)))

    min_prev_val_for_esti = 15
    is_last = fdates == pd.Series(fdates, index=sariat.index).groupby(sariat["definition"]).transform("max")
    sariat_last = (
        sariat.loc[is_last]
        .query("i_age >= 10")
        .set_index("definition", append=True)[pltcol]
        .droplevel("FileDate")
        .loc[lambda v: v > min_prev_val_for_esti]
    )

    # display(sariat)

    sariat = pd.merge_asof(
        sariat,
        sariat[[pltcol, "definition", "i_age", "workdays"]].rename(
            columns={pltcol: "prev_report", "i_age": "prev_i_age", "workdays": "prev_workdays"}
        ),
        on="FileDate",
        by=["Datum", "definition"],
        allow_exact_matches=False,
    )
    sariat = sariat.merge(sariat_last.rename("last_report"), on=["Datum", "definition"], how="left")
    sariat.set_index(["i_age", "Datum"], inplace=True, verify_integrity=True)
    # breakpoint()
    # display(sariat)
    sariat["change_compl"] = (sariat["last_report"] / sariat[pltcol]).replace(np.inf, np.nan)

    dates = sariat.index.get_level_values("Datum")
    is_recent = pd.Series(True if days is None else dates > dates.max() - timedelta(days), index=sariat.index)
    change_compl = _calc_final_factors(sariat, is_recent)
    sariat = sariat.loc[is_recent].copy()

    esti_len = 10
    ages = pd.Series(sariat.index.get_level_values("i_age"), index=sariat.index)
    min_val_for_change = 3
    is_usable = (
        (sariat[pltcol] >= min_val_for_change)
        & (sariat["prev_report"] >= min_val_for_change)
        # Otherwise reports are missing in between, and this is the change of several weeks
        & (ages - sariat["prev_i_age"] == 1)
        # Reports without a working day are not comparable
        & ~((sariat["workdays"] == 0) & (ages < _N_WEEKS_AFFECTED_BY_WORKDAYS))
        & ~((sariat["prev_workdays"] == 0) & (sariat["prev_i_age"] < _N_WEEKS_AFFECTED_BY_WORKDAYS))
    )
    # Shifted to the age in the previous report
    sariat["change_rel"] = (
        (sariat[pltcol] / sariat["prev_report"]).where(is_usable).groupby(sariat["FileDate"]).shift(1)
    )
    sariat["change_rel_cum"] = (
        sariat.groupby(["FileDate"])["change_rel"]
        .transform(lambda s: s.cumprod()[::-1])
        # Otherwise changes of older weeks are missing in the product
        .where(ages.groupby(sariat["FileDate"]).transform("max") > esti_len)
    )
    # display(sariat)

    change_rel_r = (
        sariat.loc[np.isfinite(sariat["change_rel"])]
        .groupby("i_age")["change_rel"]
        .agg(["min", "max", "median", "count"])
        .loc[lambda df: df["count"] >= _MIN_REPORTS_FOR_FACTORS, ["min", "max", "median"]]
        .sort_index()
    )
    if sariat.loc[sariat["FileDate"] == sariat["FileDate"].max(), "workdays"].eq(0).any():
        # The factors are from usual reports, so they are far too low for these weeks
        change_rel_r = change_rel_r.loc[_N_WEEKS_AFFECTED_BY_WORKDAYS:]
    # If the factor of an age is missing, there are none for newer weeks either
    change_cum_r = (
        change_rel_r.reindex(pd.RangeIndex(esti_len + 1, name="i_age"))[::-1]
        .cumprod(skipna=False)
        .sort_index()
        .dropna()
    )
    change_cum_inner_r = _summarize_factors(sariat, "change_rel_cum").loc[lambda df: df.index.isin(change_cum_r.index)]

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
        definition = sariat["definition"]

        def calc_local_esti(date: pd.Timestamp, i_age: int) -> float:
            fromdate = date - compl_after_weeks * timedelta(7)
            todate = date - (i_age + 1) * timedelta(7)
            daterng = pd.date_range(fromdate, todate, freq="W-MON")
            # print(f"{date=} {i_age=} {fromdate=} {todate=}")
            older = values.loc[pd.IndexSlice[i_age, fromdate:todate]]

            if older.sum() == 0 or len(older) != len(daterng):
                # print("short", older)
                return np.nan
            if definition.loc[(i_age, fromdate)] != definition.loc[(i_age, date)]:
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
