# TODO

Known issues that are not fixed yet. Issues in legacy code are in
[legacy-todo.md](legacy-todo.md).

- [ ] **`cov.py` is excluded from mypy** through `# mypy: ignore-errors`. Without that
      line, it has about 180 errors (December 2026). Many are only missing type
      annotations, but the others have not been checked for real bugs yet.
