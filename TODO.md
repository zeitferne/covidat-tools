# TODO

Known issues that are not fixed yet.

- [ ] **Failed downloads go unnoticed:** `dldata` only logs them, so the update workflow
      still succeeds. The Vienna wastewater URLs returned 404 until they were replaced in
      December 2026, with the last new data from 2026-05-28.
- [ ] **SARI Influenza estimates are too high, probably by about 20%:** `v202602` counts the
      diagnosis J09 as Influenza instead of "Sonstige", see the changelog at
      <https://sari-dashboard.at/en/opendata>. We have used it since the report of 2026-06-30.
      `calc_esti` compares older reports with values from after that, so its factors stay at
      about 1.19 even for old weeks, and most of the line is drawn as preliminary. Reports
      should only be compared with others that use the same definition.
- [ ] **SARI admissions by state count some patients twice:** Without `diagnosis`,
      `plt_by_state` adds up the diagnoses instead of using `Aufnahmen`. The sum is 2% higher
      on average, up to 7% in winter.
- [ ] **SARI estimates ignore the weekday of the report:** Reports from a Wednesday are more
      complete. In a backtest, the newest week was estimated about 10% too high for them
      (only 5 reports). There is only a log message, nothing in the plots.
- [ ] **SARI lines become solid too early:** `_calc_n_prelim` returns the highest unreliable
      age, not the number of weeks (one more, as ages start at 0). The solid line also starts
      one week before that, to connect the lines.
- [ ] **`calc_esti` assumes weekly reports:** After a gap (e.g. 28 days until 2026-06-30),
      `change_rel` contains the change of several weeks, but is used as that of one. This
      only affects the fallback for when `change_compl` has no data, and older estimates.
- [ ] **Cumulative SARI fallback counts one week twice:** In `_plt_estimated_line`, `unestiy`
      includes the week that is already in `estiy.iloc[unesti_len]`. No current plot is affected.
- [ ] **`calc_esti` can return infinite factors:** This happens if a week was first reported
      with 0 admissions, but later has more than 15. No current plot is affected.
- [ ] **Lower bound of the SARI fallback range is slightly too low:** The oldest reports have
      too few older weeks left after `limit_dates`, so their product in `change_rel_cum` is
      incomplete. For all admissions, the factor is 1.74 instead of 1.86 in the newest week.
