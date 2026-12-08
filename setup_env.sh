#!/bin/bash
# Activate the conda env that provides Python 3.12 and uv, then install
# the project dependencies into a .venv managed by uv.
#
# First-time setup:
#   bash setup_env.sh
#
# Subsequent activations (already installed):
#   source setup_env.sh

module load Mambaforge/23.3.1-1-hpc1-bdist
mamba activate env-protac-synth

export UV_CACHE_DIR="/proj/berzelius-2026-62/users/x_steri/.cache"

# Install core dependencies from uv.lock into .venv (idempotent).
uv sync

# protac-splitter (used only in src/data_preprocessing/) is installed without
# its declared deps because protac-splitter 0.0.1 ships an entire pip-freeze
# as exact-pinned requirements, which conflicts with aizynthfinder on rdkit,
# networkx, pillow, urllib3, and others.  The package itself works fine with
# the versions already installed above.
uv pip install --no-deps "git+https://github.com/ribesstefano/PROTAC-Splitter.git@refactor"

uv sync --extra llm_scoring

# Activate the project venv so subsequent `python` calls use it.
source .venv/bin/activate
