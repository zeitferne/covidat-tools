# TODO

Known issues that are not fixed yet.

- [ ] **Failed downloads go unnoticed:** `dldata` only logs them, so the update workflow
      still succeeds. The Vienna wastewater URLs returned 404 until they were replaced in
      December 2026, with the last new data from 2026-05-28.
- [ ] **SARI ranges for influenza are too narrow:** In the backtest, only about 78% of the
      final values with at least 30 admissions are in the 90% range one to three weeks after
      the newest week. At the start of the seasons 2024/25 and 2025/26 it was only 6 of 21,
      and all others were higher than estimated. In other weeks, it was 78 of 87.
  - Reports are less complete at the start of a season, and errors of consecutive weeks are
    similar. `_calc_spread` uses the same relative spread for all phases, dominated by the
    peak weeks. Neither holidays nor the mix of states explain the late reports.
  - It is not just an unexpectedly early wave: Completeness was lowest before the wave of
    2024/25, which was later than that of 2025/26 according to sentinel data. The dip was
    mostly in patients from 45 years, so maybe influenza is not suspected there yet. Late
    cases are mostly additional SARI admissions, not moved from Sonstige.
  - The growth explains some of it (about 25% in seasons not used for the fit), the sentinel
    onset hardly any (5%). So try the growth first, if estimates should be corrected.
  - With `--min-history 10`, the backtest includes 2023/24. Estimates were not too low at
    the start of that season, so do not just add a fixed correction.
  - Weighting all weeks equally in `_calc_spread` gives 93%, but a worse interval score, as
    all ranges get wider. Additional spread for small values gives 84% and a slightly better
    score, but a worse one for COVID.
  - Check again in March 2027, when the start of the season 2026/27 can be evaluated.
- [ ] **SARI estimates for influenza in the newest week got less accurate:** The error in the
      backtest is 16% of the final values, compared to 12% in fe8d12d, which used 380 instead
      of 500 days and median factors. With 380 days, it would be 14% now, but estimates for
      the following weeks would be worse. It only affects 2024/25, so it might be chance.
      Check this in March 2027 too.
- [ ] **SARI estimates ignore holidays within the newest week:** `count_workdays_before_report`
      only counts working days after the end of the week, so the report from 2026-12-29 is
      treated as a usual one, although 24 to 26 December were in the newest week. There is
      only a warning if there was a holiday on Thursday or Friday.
  - Final values of the newest week compared to the estimate: 1.21 (influenza 1.44, both
    above the range) in the report from 2025-12-30, but 0.99 (influenza 0.92) in that from
    2024-12-31, when the Friday after Christmas was a working day.
  - A category for any holiday in the newest week does not help: Final values were higher than
    estimated after holidays on Thursday or Friday (all SARI: 9% compared to other weeks, 15
    reports), but not after those from Monday to Wednesday (-1%, 12 reports).
  - A factor only for Thursday and Friday, from earlier reports, would have reduced the error
    for all SARI by just 7% (11 reports), and increased it for COVID by 7%. If added, use one
    factor for all diagnoses. Check again in March 2027, including the report from 2026-12-29.
