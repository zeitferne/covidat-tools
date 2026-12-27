# TODO

Known issues that are not fixed yet.

- [ ] **Failed downloads go unnoticed:** `dldata` only logs them, so the update workflow
      still succeeds. The Vienna wastewater URLs returned 404 until they were replaced in
      December 2026, with the last new data from 2026-05-28.
- [ ] **SARI ranges for influenza are too narrow:** In the backtest, only about 78% of the
      final values with at least 30 admissions are in the 90% range one to three weeks after
      the newest week (n = 36). Completeness might vary more at the start of a season, or
      similarly in consecutive reports, which `_calc_spread` does not consider.
