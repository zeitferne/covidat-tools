.DEFAULT_GOAL := help

.PHONY: help init serve fmt lint typecheck test backtest check update

help:
	@echo "  init       install all dependencies into .venv"
	@echo "  serve      open the monitoring notebook in Jupyter Lab"
	@echo "  fmt        ruff format + ruff check --fix"
	@echo "  lint       ruff check + ruff format --check"
	@echo "  typecheck  mypy --strict"
	@echo "  test       pytest"
	@echo "  backtest   compare past SARI estimates with the newest report, needs covidat-data"
	@echo "  check      lint + typecheck + test"
	@echo "  update     upgrade all locked dependencies"

init:
	uv sync

serve:
	uv run jupyter lab notebooks/monitoring.ipynb

fmt:
	uv run ruff format
	uv run ruff check --fix
	uv run ruff format

lint:
	uv run ruff check
	uv run ruff format --check --diff

typecheck:
	uv run mypy --strict src

test:
	uv run pytest

backtest:
	uv run python tests/backtest_sari.py

check: lint typecheck test

update:
	uv lock --upgrade
