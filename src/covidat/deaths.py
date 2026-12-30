"""Weekly deaths (Statistik Austria): load age-standardized rates and counts by age."""

import json
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from . import cov, util
from .covdata import add_sum_rows, sum_rows

DATADIR = util.DATAROOT / "statat-weekly-deaths"

COUNTS_DATASET = "OGD_gest_kalwo_GEST_KALWOCHE_100"
RATES_DATASET = "OGD_rate_kalwo_GEST_KALWOCHE_STR_100"
COUNTS_BY_AGE_DATASET = "OGD_gest_kalwo_alter_GEST_KALWOCHE_5J_100"

# The "jun_*" columns are relative to seasons that start in this week
SEASON_START_WEEK = 21


@dataclass(frozen=True, kw_only=True)
class DeathRates:
    data: pd.DataFrame
    """One row per state (0: Austria), sex ("mf": both) and week."""

    longstamp: str

    estimate_count: int = 0
    """Number of weeks at the end with only roughly estimated rates."""

    @property
    def estimate_disclaimer(self) -> str:
        return f" | Letzte {self.estimate_count} Wochen grob geschätzt" if self.estimate_count else ""


def _read_dataset(name: str) -> pd.DataFrame:
    return pd.read_csv(DATADIR / f"{name}_latest.csv", encoding="ascii", sep=";", decimal=",")


def _split_date_state(df: pd.DataFrame, stateprefix: str) -> None:
    df["date"] = pd.to_datetime(df["date"] + "1", format="KALW-%G%V%u")
    df["year"] = df["date"].dt.isocalendar().year.astype(int)
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["state_id"] = df["state_id"].str.removeprefix(stateprefix).astype(int)


def _map_state(state_ids: pd.Index[int]) -> pd.Index[str]:
    return state_ids.map(lambda i: "Österreich" if i == 0 else cov.BUNDESLAND_BY_ID[i])


def _sum_state_sex(df: pd.DataFrame) -> pd.DataFrame:
    agg = {c: "first" if c in ("year", "week") else "sum" for c in df.columns}
    df = add_sum_rows(df, "state_id", 0, agg)
    df = add_sum_rows(df, "sex", "mf", agg)
    df["state"] = _map_state(df.index.get_level_values("state_id"))
    return df.sort_index()


def _load_counts() -> pd.DataFrame:
    dsum = _read_dataset(COUNTS_DATASET).rename(
        columns={
            "C-KALWOCHE-0": "date",
            "C-B00-0": "state_id",
            "C-ALTERGR65-0": "age_coarse",
            "C-C11-0": "sex",
            "F-ANZ-1": "n",
        },
        errors="raise",
    )
    _split_date_state(dsum, "B00-")
    dsum["sex"] = dsum["sex"].map({"C11-1": "m", "C11-2": "f"})
    dsum["age_coarse"] = dsum["age_coarse"].map({"ALTERSGR65-1": 0, "ALTERSGR65-2": 65})
    dsum = dsum.set_index([c for c in dsum.columns if c not in ("n", "state")], verify_integrity=True)

    # We drop the over/under 65 distinction here
    dsum = sum_rows(dsum, "age_coarse", -1).reset_index("age_coarse", drop=True).sort_index()

    return _sum_state_sex(dsum).reset_index("date")


def _estimate_rates(dasr: pd.DataFrame) -> pd.DataFrame:
    """Use the counts, which are available earlier, to estimate rates for the newest weeks."""
    dasr = _load_counts()[["n", "state", "date"]].join(dasr["rate"])
    dasr_pr = dasr
    dasr_pr = dasr_pr[np.isfinite(dasr_pr["rate"]) & np.isfinite(dasr_pr["n"])]
    dasr_pr = dasr_pr.groupby([n for n in dasr_pr.index.names if n not in ("year", "week")]).last()
    dasr["rate"] = dasr["rate"].combine_first(dasr["n"] * (dasr_pr["rate"] / dasr_pr["n"]))
    # display(dasr[~np.isfinite(dasr["rate"])])
    # display(dasr[~np.isfinite(dasr["n"])])
    return dasr


def _calc_1ydate(dasr: pd.DataFrame, ycol: str) -> pd.Series[pd.Timestamp]:
    # Align around Gregorian year 2022. Most ISO-week-years start slightly before the Gregorian year,
    # but the ISO year of the Sunday (7th day) of the first ISO week will match the Gregorian year.
    return pd.Timestamp(year=2022, month=1, day=1) + (
        dasr["date"]
        - dasr[ycol].map(lambda y: pd.Timestamp(year=pd.Timestamp.fromisocalendar(y, 1, 7).year, month=1, day=1))
    )


def add_season(dasr: pd.DataFrame) -> None:
    """Add the "jun_*" columns: year in which the season of `date` starts, week, and date for a shared x axis."""
    dasr["jun_year"] = dasr["date"].dt.isocalendar().year.astype(int)
    is_prejun = dasr["date"].dt.isocalendar().week < SEASON_START_WEEK
    dasr.loc[is_prejun, "jun_year"] -= 1
    dasr["jun_week"] = dasr["date"].dt.isocalendar().week.astype(int)
    dasr.loc[is_prejun, "jun_week"] += (
        dasr["jun_year"]
        .map(lambda y: (pd.Timestamp.fromisocalendar(y + 1, 1, 1) - pd.Timedelta(1, "W")).isocalendar().week)
        .astype(int)
    )

    dasr["jun_1ydate"] = _calc_1ydate(dasr, "jun_year")


def _add_period_sums(dasr: pd.DataFrame, prefix: str, idcol: str) -> None:
    dasr.set_index(["state_id", "sex", "week", idcol], inplace=True, verify_integrity=True)
    dasr[prefix + "crate"] = dasr.groupby([idcol, "state_id", "sex"])["rate"].cumsum()
    dasr[prefix + "cprate"] = dasr.groupby([idcol, "state_id", "sex"])["prate"].cumsum()
    dasr.reset_index(inplace=True)


def _make_longstamp(last_date: pd.Timestamp) -> str:
    with open(DATADIR / f"{RATES_DATASET}_json_latest.json", "rb") as f:
        meta = json.load(f)
    meta_res = next(r for r in meta["resources"] if r["name"] == RATES_DATASET)
    moddate = util.parse_statat_date(meta_res["last_modified"])

    # print(last_date.strftime("%GW%V %d.%m.%y"))
    return (
        str(meta["extras"]["license_citation"])
        + " | Darstellung: @zeitferne | Bis "
        + last_date.strftime("%GW%V")
        + ", Stand "
        + moddate.strftime("%d.%m.%y")
    )


def load_rates(*, estimate_from_counts: bool = False) -> DeathRates:
    dasr = _read_dataset(RATES_DATASET).rename(
        columns={
            "C-KALWOCHE-0": "date",
            "C-BLWO-0": "state_id",
            "C-SEXWO-0": "sex",
            "F-ANZ-1": "n",
            "F-RATE-1": "rate",
        },
        errors="raise",
    )
    _split_date_state(dasr, "BLWO-")
    # dasr["date"] -= pd.Timedelta(25, 'W')
    # dasr["jun_year"] = (dasr["date"] - pd.Timedelta(25, 'W')).dt.isocalendar().year.astype(int)

    dasr["sex"] = dasr["sex"].map({"SEXWO-0": "mf", "SEXWO-1": "m", "SEXWO-2": "f"})
    dasr.set_index(
        [c for c in dasr.columns if c not in ("n", "state", "date", "rate")], inplace=True, verify_integrity=True
    )
    if estimate_from_counts:
        lastdate = dasr["date"].max()
        dasr = _estimate_rates(dasr)
        estimate_count = int(np.round((dasr["date"].max() - lastdate).days / 7))
    else:
        estimate_count = 0
        dasr["state"] = _map_state(dasr.index.get_level_values("state_id"))
    dasr.set_index("date", append=True, inplace=True)

    w3m = dasr.groupby(["state_id", "sex"])["rate"].rolling(5, center=True, min_periods=1).min()
    rate_min = w3m.groupby(["state_id", "sex", "week"]).min()

    # Need to move "week" before "year" to allow join
    dasr = dasr.reorder_levels(["state_id", "sex", "week", "year", "date"])

    dasr["prate"] = dasr["rate"] - rate_min
    # display(dasr["rate"], rate_min)
    dasr.reset_index(inplace=True)

    dasr["1ydate"] = _calc_1ydate(dasr, "year")
    add_season(dasr)
    _add_period_sums(dasr, "y", "year")
    _add_period_sums(dasr, "jy", "jun_year")
    # dasr.set_index(["state_id", "sex", "year", "week"], inplace=True)
    # dasr.sort_index(inplace=True)
    return DeathRates(data=dasr, longstamp=_make_longstamp(dasr["date"].max()), estimate_count=estimate_count)


def load_counts_by_age() -> pd.DataFrame:
    """Load the number of deaths and inhabitants per week, state, sex and 5-year age group."""
    d5y = _read_dataset(COUNTS_BY_AGE_DATASET).rename(
        columns={
            "C-KALWOCHE-0": "date",
            "C-B00-0": "state_id",
            "C-ALTER5-0": "age",
            "C-C11-0": "sex",
            "F-ANZ-1": "n",
        },
        errors="raise",
    )
    _split_date_state(d5y, "B00-")
    d5y["sex"] = d5y["sex"].map({"C11-1": "m", "C11-2": "f", "C11-0": "x"})
    d5y["age"] = (d5y["age"].str.removeprefix("ALTER5-").astype(int) - 1) * 5
    d5y = d5y.set_index([c for c in d5y.columns if c not in ("n", "state")]).sort_index()

    dates = pd.DatetimeIndex(d5y.index.unique("date"))
    bev5 = cov.bev_to_daily(
        cov.load_bev(ages_age_groups=False), dates.min().year - 1, dates.max().year + 1, add_at_sum=False
    ).to_frame()
    dts = pd.DatetimeIndex(bev5.index.get_level_values("Datum"))
    bev5 = bev5.loc[(dts.weekday == 0) & (dts >= dates.min()) & (dts <= dates.max())]
    bev5 = bev5.reset_index("Geschlecht")
    bev5["Geschlecht"] = bev5["Geschlecht"].map({"M": "m", "W": "f"})
    bev5.set_index("Geschlecht", append=True, inplace=True, verify_integrity=True)
    names = {"Datum": "date", "BundeslandID": "state_id", "AgeFrom": "age", "Geschlecht": "sex"}
    bev5.index = bev5.index.set_names([names[str(n)] for n in bev5.index.names])
    # display(bev5)
    weeks = pd.DatetimeIndex(bev5.index.get_level_values("date")).isocalendar()
    bev5["year"] = weeks.year.astype(int).to_numpy()
    bev5["week"] = weeks.week.astype(int).to_numpy()
    bev5.set_index(["year", "week"], append=True, inplace=True)
    bev5 = bev5.reorder_levels(cast(list[str], d5y.index.names))
    d5y = d5y.join(bev5, how="right", validate="one_to_one")
    d5y.sort_index(inplace=True)
    d5y.fillna({"n": 0}, inplace=True)
    return _sum_state_sex(d5y)
