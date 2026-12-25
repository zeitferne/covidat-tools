# TODO

Known issues that are not fixed yet.

- [ ] **Failed downloads go unnoticed:** `dldata` only logs them, so the update workflow
      still succeeds. The Vienna wastewater URLs returned 404 until they were replaced in
      December 2026, with the last new data from 2026-05-28.
- [ ] **SARI admissions by state count some patients twice:** Without `diagnosis`,
      `plt_by_state` adds up the diagnoses instead of using `Aufnahmen`. The sum is 2% higher
      on average, up to 7% in winter.
- [ ] **The range in the SARI plots is too narrow for a 90% interval:** It shows the 5% to 95%
      quantiles of past correction factors, but in the backtest only 75% to 90% of the final
      values are inside. After a holiday on Monday it is far less certain, as there are only
      eight such reports so far.
- [ ] **SARI lines become solid too early:** `_calc_n_prelim` returns the highest unreliable
      age, not the number of weeks (one more, as ages start at 0). The solid line also starts
      one week before that, to connect the lines.
- [ ] **`calc_esti` assumes weekly reports:** After a gap (e.g. 28 days until 2026-06-30),
      `change_rel` contains the change of several weeks, but is used as that of one. This
      only affects the fallback for when `change_compl` has no data, and older estimates.
- [ ] **Cumulative SARI fallback counts one week twice:** In `_plt_estimated_line`, `unestiy`
      includes the week that is already in `estiy.iloc[unesti_len]`. No current plot is affected.
- [ ] **Lower bound of the SARI fallback range is slightly too low:** The oldest reports have
      too few older weeks left after `limit_dates`, so their product in `change_rel_cum` is
      incomplete. For all admissions, the factor is 1.86 instead of 2.01 in the newest week.
- [ ] **The SARI fallback factors include reports after holidays:** Only `change_compl` leaves
      out reports without a working day after the newest week, `change_agg*` do not.
- [ ] **Beesley estimate (`local_esti`, not used in the notebook):** Except for the newest
      week, `calc_local_esti` compares with values that are up to `i_age` weeks older than the
      most recent ones. This follows Eq. (8) if t is the estimated week, but the paper's text
      says "most recently-reported". Using those is slightly more accurate in a backtest.
      It also ignores `definition_changes`, and returns nothing if any report of the last 8
      weeks is missing, as currently that of 2026-10-27.
