# TODO

Known issues that are not fixed yet. Issues in legacy code are in
[legacy-todo.md](legacy-todo.md).

- [ ] **`cov.py` is excluded from mypy** through `# mypy: ignore-errors`. Without that
      line, it has about 155 errors. They were checked for real bugs (December 2026),
      what is left are missing annotations, wrong annotations and gaps in the stubs.
