"""Compare what would have been estimated from past SARI reports with the values that were reported later.

Needs the real data in `COVAT_DATA_ROOT`, so this is not run by pytest. Use `make backtest`.

The values from the newest report are treated as final, or if a diagnosis was redefined in the meantime, those from the
last report before that.
"""

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

from covidat import sari, sari_plots
from covidat.covdata import calc_esti

COLUMNS = ["Aufnahmen", *sari.DIAGNOSES]
MIN_FINAL = 30  # Relative errors of smaller values are mostly noise
MIN_AGE_OF_FINAL = 10  # Weeks until the values are regarded as final
MIN_HISTORY = 60  # Reports needed before the first estimate, more than a year


def backtest(hist: pd.DataFrame, max_age: int) -> pd.DataFrame:
    """Estimate from each report, using only that and older ones."""
    data = hist[COLUMNS].groupby(["FileDate", "Datum"]).sum()
    fdates = data.index.unique("FileDate").sort_values()
    results = []
    for fdate in fdates[MIN_HISTORY:-1]:
        known = sari.limit_dates(data.loc[:fdate], days=sari_plots.NDAYS_YEAR)
        for col in COLUMNS:
            changes = sari.definition_changes(col)
            final = data[col].xs(max(fd for fd in fdates if not any(fdate < c <= fd for c in changes)))
            final = final[final.index <= final.index.max() - timedelta(7 * MIN_AGE_OF_FINAL)]
            esti = calc_esti(known[col], definition_changes=changes)
            last = sari_plots._last_values(esti, col)
            result = pd.DataFrame({"reported": last}).join(esti.change_compl[["min", "median", "max"]], on="i_age")
            result = result.reset_index().loc[lambda df: df["i_age"] <= max_age]
            results.append(result.assign(diagnosis=col, final=result["Datum"].map(final)))
    return pd.concat(results, ignore_index=True).loc[lambda df: df["final"] >= MIN_FINAL]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Values are relative to the final value, so 1 is a perfect estimate."""
    factors = results[["min", "median", "max"]].replace([np.inf, -np.inf], np.nan)
    low, estimate, high = (factors[c] * results["reported"] / results["final"] for c in factors.columns)
    rel = results[["diagnosis", "i_age"]].assign(
        reported=results["reported"] / results["final"],
        estimate=estimate,
        in_range=((low <= 1) & (high >= 1)).astype(float).where(low.notna() & high.notna()),
    )
    grouped = rel.groupby(["diagnosis", "i_age"], sort=False)
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "n_estimated": grouped["estimate"].count(),
            "reported": grouped["reported"].median(),
            "q10": grouped["estimate"].quantile(0.1),
            "median": grouped["estimate"].median(),
            "q90": grouped["estimate"].quantile(0.9),
            "in_range": grouped["in_range"].mean(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", help="only use this state, e.g. Wien")
    parser.add_argument("--max-age", type=int, default=3, help="highest age in weeks to show (default: %(default)s)")
    args = parser.parse_args()

    hist = sari.load_by_hospital()
    if args.state:
        hist = hist.xs(args.state, level="Bundesland")
    print(summarize(backtest(hist, args.max_age)).round(2).to_string())


if __name__ == "__main__":
    main()
