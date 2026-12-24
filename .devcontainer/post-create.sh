#!/usr/bin/env bash
# Sets up .venv for the editor, Jupyter kernels and direct use of the scripts,
# from the same lock files that hatch uses for its own environments.
set -euo pipefail
cd "$(dirname "$0")/.."

# .venv is a volume that survives rebuilds, so it may already be populated.
uv venv --allow-existing .venv
uv pip install -r requirements.txt -r requirements/requirements-notebooks.txt -e .

# The collect* scripts expect COVAT_COLLECT_ROOT to exist; it is not in git.
mkdir -p "$COVAT_COLLECT_ROOT"
