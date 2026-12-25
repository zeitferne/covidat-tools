# TODO

Known issues that are not fixed yet. Issues in legacy code are in
[legacy-todo.md](legacy-todo.md).

- [ ] **Vienna wastewater downloads fail:** the three `stp.wien.gv.at` URLs in
      `dldata.toml` (`wienww_cov`, `wienww_flu`, `wienww_rsv`) return 404 (seen on
      2026-12-25). The last new data is from 2026-05-28. The update workflow still
      succeeds, as failed downloads are only logged.
