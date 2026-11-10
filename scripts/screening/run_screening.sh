#!/bin/bash
# run_screening.sh -- launch scripts/screening/screen_candidates.py inside the
# Apptainer image that method needs.
#
# No method can run in another's environment: the RetroTAC ensemble needs the
# repo's own Python 3.12 venv, RAscore/FSscore need scoring.sif's *second*
# Python-3.10 interpreter (/opt/venv-scoring/bin/python), and DeepPSA needs its
# own conda environment plus its baked-in checkout at /opt/deeppsa. This script
# encodes that mapping so callers only pick a method. Nothing here needs
# `module load` -- every interpreter and dependency lives inside the image.
#
# Usage (from the repo root):
#   bash scripts/screening/run_screening.sh <method> [extra screen_candidates.py args...]
#
#   method: retrotac | deeppsa | rascore | fsscore
#
# Examples:
#   bash scripts/screening/run_screening.sh rascore \
#       --input outputs/negative_data/synthetic_standardized.csv \
#       --smiles-col "PROTAC SMILES" --top-n 100
#
#   # GPU paths (retrotac's GNN members, fsscore): request an allocation, and
#   # set GPU=1 so --nv is passed through. On Berzelius:
#   srun -A berzelius-2026-62 -p berzelius --gpus=1 --cpus-per-task=16 --time=04:00:00 \
#       env GPU=1 bash scripts/screening/run_screening.sh retrotac \
#           --input outputs/negative_data/synthetic_standardized.csv \
#           --smiles-col "PROTAC SMILES" --device cuda --gnn-batch-size 512
#
# Environment overrides:
#   GPU=1            add --nv (needs a real GPU allocation; the login node's
#                    GPU is compute_mode=Prohibited and will fail)
#   APPTAINER_BIN    apptainer executable (default: apptainer)
#   SIF_DIR          directory holding the .sif images (default: apptainer/)
set -euo pipefail

if [ "$#" -lt 1 ]; then
    sed -n '2,36p' "$0" >&2
    exit 1
fi

METHOD="$1"; shift

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

APPTAINER_BIN="${APPTAINER_BIN:-apptainer}"
SIF_DIR="${SIF_DIR:-$REPO_ROOT/apptainer}"
SCRIPT="scripts/screening/screen_candidates.py"

case "$METHOD" in
    retrotac)
        SIF="$SIF_DIR/inference.sif"
        PYTHON="python"
        ;;
    rascore|fsscore)
        SIF="$SIF_DIR/scoring.sif"
        # scoring.sif ships two interpreters; the heavy SA/SC/RA/SYBA/GASA/FS
        # stack lives only in this one (see apptainer/scoring.def).
        PYTHON="/opt/venv-scoring/bin/python"
        ;;
    deeppsa)
        SIF="$SIF_DIR/deeppsa.sif"
        PYTHON="python"
        ;;
    *)
        echo "unknown method: $METHOD (expected retrotac, deeppsa, rascore or fsscore)" >&2
        exit 1
        ;;
esac

if [ ! -f "$SIF" ]; then
    echo "missing image: $SIF -- build it first, see apptainer/README.md:" >&2
    echo "    apptainer build --fakeroot $SIF ${SIF%.sif}.def" >&2
    exit 1
fi

NV=()
[ "${GPU:-0}" = "1" ] && NV=(--nv)

if [ "$METHOD" = "deeppsa" ]; then
    # deeppsa.def has no %files section and expects no live repo mount, so the
    # checkout is bound wholesale at /opt/repo just to reach this script and
    # the input/output paths.
    exec "$APPTAINER_BIN" exec "${NV[@]}" \
        --bind "$REPO_ROOT":/opt/repo --pwd /opt/repo \
        "$SIF" "$PYTHON" "$SCRIPT" --method "$METHOD" "$@"
fi

# bind_live_repo.sh mounts the live checkout over the image's baked snapshot at
# /opt/repo, so edits to the script are picked up with no rebuild. It skips
# external/, which is what keeps scoring.sif's baked vendor scorer weights
# visible.
# shellcheck disable=SC2046
exec "$APPTAINER_BIN" exec "${NV[@]}" $(bash apptainer/bind_live_repo.sh) --pwd /opt/repo \
    "$SIF" "$PYTHON" "$SCRIPT" --method "$METHOD" "$@"
