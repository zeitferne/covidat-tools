# TODO

Known issues that are not fixed yet. Issues in legacy code are in
[legacy-todo.md](legacy-todo.md).

- [ ] **`cov.py` is excluded from mypy** through `# mypy: ignore-errors`. Without that
      line, it has about 180 errors. They were checked for real bugs (December 2026),
      what is left are missing annotations, wrong annotations and gaps in the stubs.
- [ ] **`cov.py`: unused functions that do not work.** `mangle_eimpf` and `load_eimpf`
      (vaccination data) call `drop` in a way that pandas 2 does not support anymore,
      `parsedtonly` fails for a `Series`.
- [ ] **`cov.py`: `main` needs AGES data from the last days**, but the last data is from
      2023-06-30. It only works with the date set to that day.
