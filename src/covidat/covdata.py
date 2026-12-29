from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.stats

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
_ESTI_LEN = 10  # Values that are older than this many weeks are regarded as final
_RANGE_QUANTILES = (0.05, 0.95)


@dataclass(frozen=True, kw_only=True)
class EstiInfo:
    """Estimated final values, see `calc_esti`."""

    reports: pd.DataFrame
    """All reports, with the index levels i_age (age in weeks) and Datum."""
    newest: pd.DataFrame
    """The newest report, newest week first: `reported`, `estimate`, and `low` to `high`, which is expected to contain
    the final value with 90%. There is no estimate for weeks without comparable reports."""
    factors: pd.DataFrame
    """By age: `factor` from reported to final values, and by how much it varies (`spread`, relative)."""
    esti_len: int


def count_workdays_before_report(fdates: pd.DatetimeIndex, newest_weeks: pd.DatetimeIndex) -> npt.NDArray[np.int64]:
    """Count the working days between the end of the newest reported week (given by its Monday) and the report."""
    return count_workdays(newest_weeks + timedelta(7), fdates.tz_convert("Europe/Vienna").tz_localize(None))


def _calc_factors(
    sariat: pd.DataFrame, col: str, is_recent: pd.Series[bool], *, newest_without_workday: bool
) -> pd.Series[float]:
    """Get the factors from reported to final values by age, see `calc_esti`. It is nan if too little is known."""
    ages = pd.Series(sariat.index.get_level_values("i_age"), index=sariat.index)
    is_comparable = (sariat["workdays"] > 0) | (ages >= _N_WEEKS_AFFECTED_BY_WORKDAYS)
    is_prev_comparable = (sariat["prev_workdays"] > 0) | (sariat["prev_i_age"] >= _N_WEEKS_AFFECTED_BY_WORKDAYS)
    # Otherwise reports are missing in between, and this is the change of several weeks
    is_usable = is_comparable & (ages - sariat["prev_i_age"] == 1) & sariat[[col, "prev_report"]].notna().all(axis=1)

    def calc_changes(is_used: pd.Series[bool]) -> pd.Series[float]:
        by_age = sariat.loc[is_used].groupby("prev_i_age")
        changes = (by_age[col].sum() / by_age["prev_report"].sum()).where(by_age.size() >= _MIN_REPORTS_FOR_FACTORS)
        # Few cases are still added to older weeks. If this is not known, the values are regarded as final
        n_ages = int(max(_ESTI_LEN, ages.max())) + 1
        changes = changes.replace(np.inf, np.nan).reindex(pd.RangeIndex(n_ages, name="i_age"))
        return changes.where(changes.notna() | (changes.index <= _ESTI_LEN), 1)

    # If the change of an age is missing, there are no factors for newer weeks either
    factors = calc_changes(is_usable & is_recent & is_prev_comparable)[::-1].cumprod(skipna=False).sort_index()
    if newest_without_workday:
        # As such reports are rare, older ones are used too. Only the change to the next report is unusual.
        first_changes = calc_changes(is_usable & ~is_prev_comparable)
        is_affected = factors.index < _N_WEEKS_AFFECTED_BY_WORKDAYS
        factors = factors.mask(is_affected, first_changes * factors.shift(-1))
    return factors.loc[:_ESTI_LEN]


def _predict_missing(
    reported: pd.Series[float], factors: pd.Series[float]
) -> tuple[pd.Series[float], pd.Series[float], pd.Series[float]]:
    """Get mean and variance of the number of values that are still missing, and the expected final value.

    If each case is already known with a probability of 1 / factor, the number of missing ones has a negative binomial
    distribution. Adding 0.5 (Jeffreys prior) allows for missing ones even if none are reported yet.
    """
    expected = (reported + 0.5) * factors
    mean = (expected - reported - 0.5).clip(lower=0)
    return mean, mean * factors, expected


def _calc_spread(
    sariat: pd.DataFrame,
    col: str,
    factors: pd.Series[float],
    is_recent: pd.Series[bool],
    *,
    newest_without_workday: bool,
) -> pd.Series[float]:
    """Get by how much factors vary (relative standard deviation) in addition to chance, by age."""
    ages = pd.Series(sariat.index.get_level_values("i_age"), index=sariat.index)
    is_affected = ages < _N_WEEKS_AFFECTED_BY_WORKDAYS
    no_workday = sariat["workdays"] == 0
    is_comparable = is_recent & ~(no_workday & is_affected)
    if newest_without_workday:
        is_comparable = is_comparable.mask(is_affected, no_workday)
    known = sariat.loc[is_comparable & (ages <= _ESTI_LEN) & sariat[[col, "last_report"]].notna().all(axis=1)]

    mean, chance_variance, expected = _predict_missing(
        known[col], pd.Series(factors.reindex(known.index.get_level_values("i_age")).to_numpy(), index=known.index)
    )
    excess = (known["last_report"] - known[col] - mean) ** 2 - chance_variance
    variance = (excess.groupby("i_age").sum() / (expected**2).groupby("i_age").sum()).clip(lower=0)
    count = known.groupby("i_age").size().where(lambda n: n >= _MIN_REPORTS_FOR_FACTORS)
    # Wider if it is only known from few reports, like a prediction interval with Student's t-distribution
    uncertainty = scipy.stats.t.ppf(0.95, count - 1) / scipy.stats.norm.ppf(0.95) * np.sqrt(1 + 1 / count)
    return cast("pd.Series[float]", np.sqrt(variance) * uncertainty).reindex(factors.index)


def _estimate_final(reported: pd.Series[float], factors: pd.DataFrame) -> pd.DataFrame:
    """Estimate final values and their range. `reported` must have the index level i_age."""
    ages = reported.index.get_level_values("i_age")
    by_age = factors.reindex(ages).set_axis(reported.index)
    by_age.loc[ages > _ESTI_LEN] = [1, 0]
    mean, chance_variance, expected = _predict_missing(reported, by_age["factor"])
    p = (mean / (chance_variance + (by_age["spread"] * expected) ** 2)).where(mean > 0)
    result = pd.DataFrame({"reported": reported, "estimate": reported * by_age["factor"]})
    for name, quantile in zip(("low", "high"), _RANGE_QUANTILES, strict=True):
        missing = pd.Series(scipy.stats.nbinom.ppf(quantile, mean * p / (1 - p), p), index=reported.index)
        result[name] = reported + missing.mask(mean == 0, 0)
    return result


def calc_esti(
    sariat_s: pd.Series,
    *,
    days: int | None = None,
    definition_changes: Sequence[pd.Timestamp] = (),
) -> EstiInfo:
    """Estimate the final values of the newest report from how previous ones were still changed.

    The estimate uses the chain ladder method, which insurers use for claims that are reported late: The change from
    each age to the next is the sum of all values at the higher age, divided by the sum of the same weeks one report
    earlier. The product of all following changes is the factor from a reported to the final value. Using sums, large
    values have more weight, and small ones or zeros do not need to be excluded.

    The range considers two reasons why final values are different: Chance, which matters most for small values, and
    that completeness varies between reports, which has the same relative influence on all values. See
    `_predict_missing` and `_calc_spread`.

    Only the weeks of the last `days` are used and returned. Nevertheless, pass all reports, as older ones are
    needed if there was no working day before the newest report.

    `definition_changes` are the times since when reports use a different definition, also for older weeks. Reports are
    only compared with others that use the same one.
    """
    # display(sariat)
    pltcol = str(sariat_s.name)
    sariat = sariat_s.to_frame(pltcol)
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
    newest_without_workday = bool(workdays[newest_weeks.index.argmax()] == 0)

    is_last = fdates == pd.Series(fdates, index=sariat.index).groupby(sariat["definition"]).transform("max")
    sariat_last = (
        sariat.loc[is_last & (sariat["i_age"] > _ESTI_LEN)]
        .set_index("definition", append=True)[pltcol]
        .droplevel("FileDate")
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

    dates = sariat.index.get_level_values("Datum")
    is_recent = pd.Series(True if days is None else dates > dates.max() - timedelta(days), index=sariat.index)
    factor = _calc_factors(sariat, pltcol, is_recent, newest_without_workday=newest_without_workday)
    spread = _calc_spread(sariat, pltcol, factor, is_recent, newest_without_workday=newest_without_workday)
    factors = pd.DataFrame({"factor": factor, "spread": spread})

    sariat = sariat.loc[is_recent].sort_index()
    # display(sariat)
    newest = cast("pd.Series[float]", sariat.loc[sariat["FileDate"] == sariat["FileDate"].max(), pltcol])
    return EstiInfo(reports=sariat, newest=_estimate_final(newest, factors), factors=factors, esti_len=_ESTI_LEN)
