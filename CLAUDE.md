# CLAUDE.md

See [README.md](README.md) for setup and environment variables, and
[TODO.md](TODO.md) for known issues. Log problems you find but do not fix there.

The notebooks `covidat-old`, `Sterbetafeln` and `zscores` were removed in December 2026, but
their last versions are still published in the `gh-pages` branch. Do not delete them there.

## Checks

- `uv run ruff check` and `uv run ruff format`, both include the notebooks.
  Everything is ruff-clean, keep it that way.
- `uv run mypy --strict src` reports no errors, keep it that way.
- `uv run pytest` must pass. It only covers the SARI estimation, the flu season
  comparison and the comparison of downloads so far, with synthetic data. For other
  refactorings, compare the output before and after the change.
- Known bugs have tests marked as `xfail`. Remove the mark when fixing them.
- `make backtest` compares past SARI estimates with later reports. Run it before and
  after changing the estimation. It needs `covidat-data`.

## Ruff conventions

- Do not apply unsafe fixes across the board. Select rules and review the diff.
- `import colorcet` looks unused, but registers the `cet_*` colormaps. Keep it.
- `zip()`: use `strict=True`, unless unequal lengths are expected.
- Variables that are only used by commented-out code are commented out too, not
  deleted.
- Before "fixing" odd-looking code by reverting it, look up its purpose in the git
  history.

## Notebooks

- Edit only the cell sources. Do not execute notebooks in place, write the result
  somewhere else. Outputs are not committed: the `strip-notebook-output` git filter
  removes them, but it has to be configured in each clone.
- Refer to cells by cell ID, as cell numbers shift.
- Run them with `notebooks/` as the working directory. `monitoring` must run without
  errors and take about a minute at most.
- When comparing outputs, ignore timestamps, memory addresses, line numbers in
  warnings and how text output is split into chunks.

## Keep output small

Notebook cells, notebook diffs and ruff's full output are long. Write them to a file
and print only a summary or the lines needed.
