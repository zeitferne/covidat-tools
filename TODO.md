# TODO

Known issues that are not fixed yet.

- [ ] **Failed downloads go unnoticed:** `dldata` only logs them, so the update workflow
      still succeeds. The Vienna wastewater URLs returned 404 until they were replaced in
      December 2026, with the last new data from 2026-05-28.
- [ ] **`collecthydro` output is unused:** no notebook reads it anymore, but the update
      workflow still runs it (about 30 seconds).
