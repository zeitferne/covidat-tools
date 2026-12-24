# CLAUDE.md

See [README.md](README.md) for setup and environment variables, and
[TODO.md](TODO.md) for known issues. Log problems you find but do not fix there.
`covidat-old`, `Sterbetafeln`, `collectwien` and `cmpdead` are legacy: do not fix their
issues, but log them in [legacy-todo.md](legacy-todo.md) instead.

## Checks

- `uv run ruff check` and `uv run ruff format`, both include the notebooks.
  Everything is ruff-clean, keep it that way.
- `uv run mypy --strict src` reports no errors, keep it that way. `cov.py` and
  `cmpdead.py` are excluded through `# mypy: ignore-errors`.
- There are no automated tests. For refactorings, compare the output before and
  after the change.

## Ruff conventions

- Do not apply unsafe fixes across the board. Select rules and review the diff.
- `import colorcet` looks unused, but registers the `cet_*` colormaps. Keep it.
- `zip()`: use `strict=True`, unless unequal lengths are expected.
- Dates parsed in `extractlk` are deliberately naive Vienna local time. Do not mix
  them with timezone-aware ones.
- Variables that are only used by commented-out code are commented out too, not
  deleted.
- Before "fixing" odd-looking code by reverting it, look up its purpose in the git
  history.

## Notebooks

- Edit only the cell sources. Do not execute notebooks in place, write the result
  somewhere else. Outputs are not committed: the `strip-notebook-output` git filter
  removes them, but it has to be configured in each clone.
- Refer to cells by cell ID, as cell numbers shift.
- Run them with `notebooks/` as the working directory. `monitoring` and `zscores`
  must run without errors and take about a minute at most.
- `covidat-old` takes about 2 minutes and needs data that has to be unpacked first,
  see legacy-todo.md. Even then, 24 cells fail without the full AGES history. Compare the
  failing cells before and after a change.
- `Sterbetafeln` lacks an input file, so most of its cells always fail.
- When comparing outputs, ignore timestamps, memory addresses, line numbers in
  warnings and how text output is split into chunks.
- With `DISPLAY_SHORTRANGE_DIAGS = True`, `covidat-old` runs many more plots. Use
  that in a temporary copy to test more code.

## Keep output small

Notebook cells, notebook diffs and ruff's full output are long. Write them to a file
and print only a summary or the lines needed.
