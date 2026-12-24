.DEFAULT_GOAL := help

.PHONY: help init serve fmt lint typecheck check update

help:
	@echo "  init       install all dependencies into .venv"
	@echo "  serve      open the monitoring notebook in Jupyter Lab"
	@echo "  fmt        black + ruff check --fix"
	@echo "  lint       ruff check + black --check"
	@echo "  typecheck  mypy --strict"
	@echo "  check      lint + typecheck"
	@echo "  update     upgrade all locked dependencies"

init:
	uv sync

serve:
	uv run jupyter lab notebooks/monitoring.ipynb

fmt:
	uv run black .
	uv run ruff check --fix .
	uv run black .

lint:
	uv run ruff check .
	uv run black --check --diff .

typecheck:
	uv run mypy --strict src

check: lint typecheck

update:
	uv lock --upgrade
