"""Working days in Austria."""

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, EasterMonday, Holiday
from pandas.tseries.offsets import Day, Easter


class AustrianHolidays(AbstractHolidayCalendar):
    """Public holidays in all of Austria, so without e.g. those of the patron saints of the states."""

    rules = [  # noqa: RUF012  # Defined like this in the base class
        Holiday("Neujahr", month=1, day=1),
        Holiday("Heilige Drei Könige", month=1, day=6),
        EasterMonday,
        Holiday("Staatsfeiertag", month=5, day=1),
        Holiday("Christi Himmelfahrt", month=1, day=1, offset=[Easter(), Day(39)]),
        Holiday("Pfingstmontag", month=1, day=1, offset=[Easter(), Day(50)]),
        Holiday("Fronleichnam", month=1, day=1, offset=[Easter(), Day(60)]),
        Holiday("Mariä Himmelfahrt", month=8, day=15),
        Holiday("Nationalfeiertag", month=10, day=26),
        Holiday("Allerheiligen", month=11, day=1),
        Holiday("Mariä Empfängnis", month=12, day=8),
        Holiday("Christtag", month=12, day=25),
        Holiday("Stefanitag", month=12, day=26),
    ]


def count_workdays(start: pd.DatetimeIndex, end: pd.DatetimeIndex) -> npt.NDArray[np.int64]:
    """Count the days from Monday to Friday that are no public holidays, including `start` but not `end`."""
    holidays = AustrianHolidays().holidays(start.min(), end.max())
    return np.busday_count(
        start.to_numpy().astype("datetime64[D]"),
        end.to_numpy().astype("datetime64[D]"),
        holidays=holidays.to_numpy().astype("datetime64[D]"),
    )
