# TODO

Known issues that are not fixed yet.

- [ ] **Failed downloads go unnoticed:** `dldata` only logs them, so the update workflow
      still succeeds. The Vienna wastewater URLs returned 404 until they were replaced in
      December 2026, with the last new data from 2026-05-28.
- [ ] **The range in the SARI plots is too narrow for a 90% interval:** It shows the 5% to 95%
      quantiles of past correction factors, but in the backtest only 75% to 90% of the final
      values are inside. After a holiday on Monday it is far less certain, as there are only
      eight such reports so far.
- [ ] **Beesley estimate (`local_esti`, not used in the notebook):** Except for the newest
      week, `calc_local_esti` compares with values that are up to `i_age` weeks older than the
      most recent ones. This follows Eq. (8) if t is the estimated week, but the paper's text
      says "most recently-reported". Using those is slightly more accurate in a backtest.
      There is no estimate if any report of the last 8 weeks is missing, as currently that of
      2026-10-27.
