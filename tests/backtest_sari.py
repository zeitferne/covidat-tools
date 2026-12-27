"""Compare what would have been estimated from past SARI reports with the values that were reported later.

Needs the real data in `COVAT_DATA_ROOT`, so this is not run by pytest. Use `make backtest`.

The values from the newest report are treated as final, or if a diagnosis was redefined in the meantime, those from the
last report before that.

The estimates from the fallback factors are shown for all weeks (`fb_*`), although the plots only use them if there are
no others. This is mostly the case for small values, use a lower `--min-final` to include these.

The second table rates the ranges as shown in the plots, by the reported value. It includes all weeks, as `--min-final`
would leave out those where a small reported value was a good estimate. Everything there is relative to the sum of the
final values, and lower is better:
- `error`: absolute error of the estimate
- `width`: width of the range
- `score`: interval score, the width plus a penalty for final values outside of the range. Use it to compare methods, as
  neither too narrow nor too wide ranges improve it. Only valid if `n_range` is the same.
"""

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

from covidat import sari, sari_plots
from covidat.covdata import calc_esti

COLUMNS = ["Aufnahmen", *sari.DIAGNOSES]
DEFAULT_MIN_FINAL = 30  # Relative errors of smaller values are mostly noise
MIN_AGE_OF_FINAL = 10  # Weeks until the values are regarded as final
RANGE_ALPHA = 0.1  # Share of values expected outside of the range
REPORTED_BINS = {"0": 0, "1-2": 2, "3-9": 9, "10-29": 29, "30-99": 99, "100+": np.inf}  # Upper limits
MIN_HISTORY = 60  # Reports needed before the first estimate, more than a year


def backtest(hist: pd.DataFrame, max_age: int) -> pd.DataFrame:
    """Estimate from each report, using only that and older ones."""
    data = hist[COLUMNS].groupby(["FileDate", "Datum"]).sum()
    fdates = data.index.unique("FileDate").sort_values()
    results = []
    for fdate in fdates[MIN_HISTORY:-1]:
        known = data.loc[:fdate]
        for col in COLUMNS:
            changes = sari.definition_changes(col)
            final = data[col].xs(max(fd for fd in fdates if not any(fdate < c <= fd for c in changes)))
            final = final[final.index <= final.index.max() - timedelta(7 * MIN_AGE_OF_FINAL)]
            esti = calc_esti(known[col], days=sari_plots.NDAYS_YEAR, definition_changes=changes)
            last = sari_plots._last_values(esti, col)
            result = pd.DataFrame({"reported": last}).join(esti.change_compl[["low", "median", "high"]], on="i_age")
            result = result.join(esti.change_agg_cum.rename("fallback"), on="i_age")
            result = result.join(esti.change_agg_inner_cum[["low", "high"]].add_prefix("fallback_"), on="i_age")
            result = result.reset_index().loc[lambda df: df["i_age"] <= max_age]
            results.append(result.assign(diagnosis=col, final=result["Datum"].map(final)))
    return pd.concat(results, ignore_index=True).dropna(subset=["reported", "final"])


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Values are relative to the final value, so 1 is a perfect estimate."""
    factors = results[["low", "median", "high"]].replace([np.inf, -np.inf], np.nan)
    low, estimate, high = (factors[c] * results["reported"] / results["final"] for c in factors.columns)
    rel = results[["diagnosis", "i_age"]].assign(
        fallback=results["fallback"] * results["reported"] / results["final"],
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
            "fb_n": grouped["fallback"].count(),
            "fb_q10": grouped["fallback"].quantile(0.1),
            "fb_median": grouped["fallback"].median(),
            "fb_q90": grouped["fallback"].quantile(0.9),
        }
    )


def summarize_ranges(results: pd.DataFrame) -> pd.DataFrame:
    """Rate the estimates and ranges by age and reported value, see the module docstring."""
    reported, final = results["reported"], results["final"]
    estimate = reported * results["median"].fillna(results["fallback"])
    # Rounded outwards, as there are only whole admissions
    low = np.floor(reported * results["low"].fillna(results["fallback_low"]))
    high = np.ceil(reported * results["high"].fillna(results["fallback_high"]))
    has_range = low.notna() & high.notna() & estimate.notna()
    width = high - low
    outside = (low - final).clip(lower=0) + (final - high).clip(lower=0)
    size = pd.cut(reported, [-1, *REPORTED_BINS.values()], labels=list(REPORTED_BINS))
    rated = pd.DataFrame(
        {
            "i_age": results["i_age"],
            "size": size,
            "final": final,
            "in_range": (outside == 0).astype(float),
            "error": (estimate - final).abs(),
            "width": width,
            "score": width + 2 / RANGE_ALPHA * outside,
        }
    )
    n = rated.groupby(["i_age", "size"], observed=True).size()
    grouped = rated[has_range].groupby(["i_age", "size"], observed=True)
    sums = grouped[["error", "width", "score"]].sum().div(grouped["final"].sum(), axis="index")
    return pd.DataFrame({"n": n, "n_range": grouped.size(), "in_range": grouped["in_range"].mean()}).join(sums)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", help="only use this state, e.g. Wien")
    parser.add_argument("--max-age", type=int, default=3, help="highest age in weeks to show (default: %(default)s)")
    parser.add_argument(
        "--min-final",
        type=int,
        default=DEFAULT_MIN_FINAL,
        help="ignore weeks with smaller final values in the first table, at least 1 (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.min_final < 1:
        parser.error("--min-final must be at least 1")

    hist = sari.load_by_hospital()
    if args.state:
        hist = hist.xs(args.state, level="Bundesland")
    results = backtest(hist, args.max_age)
    print(summarize(results[results["final"] >= args.min_final]).round(2).to_string())
    print("\nBy reported value:")
    print(summarize_ranges(results).round(2).to_string())


if __name__ == "__main__":
    main()
