#!/bin/bash
# Account: the one this user is actually associated with today (verified with
# `sacctmgr show assoc user=$USER`). The older slurm/train_cv_array_*.sh carry
# `Berzelius-2026-62`, which no longer resolves ("Invalid account or
# account/partition combination"). An #SBATCH directive cannot read an
# environment variable, so override on the command line: `sbatch -A <acct> ...`.
#SBATCH --account=berzelius-2026-299
#SBATCH --partition=berzelius
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH -J screening
#SBATCH --output=logs/screening/%x_%j.out
#SBATCH --error=logs/screening/%x_%j.err
#
# Top-N synthesizability screening of a (large) SMILES CSV with one of four
# scorers, via scripts/screening/run_screening.sh -- which picks the Apptainer
# image the method needs. One method per job, since no single image imports
# all four (see scripts/screening/screen_candidates.py's module docstring).
#
# The log directory must exist BEFORE submitting, or SLURM drops the job:
#     mkdir -p logs/screening
#
# Submit (method is the first argument; everything after it is forwarded to
# screen_candidates.py verbatim):
#     sbatch slurm/screen_candidates.sh rascore
#     sbatch slurm/screen_candidates.sh retrotac --top-n 500
#     sbatch -J screen_fs --time=2-00:00:00 slurm/screen_candidates.sh fsscore
#
# Everything else is an environment-variable override, e.g.
#     INPUT=data/my_library.csv SMILES_COL=smiles TOP_N=250 \
#         sbatch slurm/screen_candidates.sh deeppsa
#
# Methods, and what this script does differently for each:
#   retrotac  27-member Caruana ensemble      GPU (13 GNN members), --nv
#   fsscore   FSscore RankNet                 GPU, --nv
#   rascore   RAscore XGB                     CPU only
#   deeppsa   DeepPSA (its own image)         CPU by default (GPU=1 to use it)
#
# Note on --gpus=1: the `berzelius` partition allocates GPU nodes regardless,
# so the request is kept for every method rather than made conditional (an
# #SBATCH directive cannot depend on the method argument). The CPU-only
# methods simply leave it idle -- for a long rascore run, override with
# `sbatch --gpus=0 ...` if the queue prefers it.

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: sbatch slurm/screen_candidates.sh <retrotac|deeppsa|rascore|fsscore> [args...]" >&2
    exit 1
fi

METHOD="$1"; shift

# Run from the repo root regardless of where sbatch was invoked from. The
# fallback lets the same script be run directly (bash/srun) for a smoke test.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# A host PYTHONPATH (e.g. from an EasyBuild module) is inherited by the
# container and shadows the image's own site-packages -- see CLAUDE.md.
module purge 2>/dev/null || true
unset PYTHONPATH

# The screening pool: a 10k-row sample of outputs/negative_data/
# synthetic_standardized.csv (~1.3M rows), from which each method selects its
# top 100. The default wall time above is sized for this pool -- a larger pool
# scales roughly linearly (the 100k sample ~10x, the full file ~130x), so raise
# --time accordingly when overriding INPUT (partition maximum: 3-00:00:00).
INPUT=${INPUT:-outputs/screening/synthetic_standardized_sample10000.csv}
SMILES_COL=${SMILES_COL:-PROTAC SMILES}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/screening}
TOP_N=${TOP_N:-100}
CHUNK_SIZE=${CHUNK_SIZE:-5000}
# Keep every molecule's score, not just the selected top N (cheap at this pool
# size, and what any cross-method comparison needs). SAVE_ALL_SCORES=0 to skip.
SAVE_ALL=()
[ "${SAVE_ALL_SCORES:-1}" = "1" ] && SAVE_ALL=(--save-all-scores)

case "$METHOD" in
    retrotac)
        GPU=${GPU:-1}
        DEVICE=${DEVICE:-cuda}
        # Both xgboost and torch members load into this one process, and their
        # bundled libomp copies segfault together unless threading is pinned
        # first (CLAUDE.md). Featurization still parallelizes via --n-jobs,
        # which forks rather than threads.
        export OMP_NUM_THREADS=1
        EXTRA=(--device "$DEVICE"
               --gnn-batch-size "${GNN_BATCH_SIZE:-512}"
               --n-jobs "${N_JOBS:-${SLURM_CPUS_PER_TASK:-1}}"
               --model "${MODEL:-ailab-bio/RetroTAC}"
               --load-strategy "${LOAD_STRATEGY:-eager}")
        ;;
    fsscore)
        GPU=${GPU:-1}
        DEVICE=${DEVICE:-cuda}
        export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
        EXTRA=(--device "$DEVICE"
               --batch-size "${BATCH_SIZE:-256}"
               --num-workers "${NUM_WORKERS:-4}")
        ;;
    rascore)
        GPU=${GPU:-0}
        export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
        EXTRA=()
        ;;
    deeppsa)
        GPU=${GPU:-0}
        export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
        EXTRA=()
        ;;
    *)
        echo "unknown method: $METHOD" >&2
        exit 1
        ;;
esac

# The RetroTAC ensemble is pulled from the private ailab-bio/RetroTAC Hub repo,
# and compute nodes have no outbound internet: the snapshot must already be in
# the cache (pre-fetch on the login node), or --model/MODEL must point at a
# local directory. HF_TOKEN comes from .env, and HF_HOME is redirected off
# $HOME. Both are exported into the container via APPTAINERENV_*.
if [ "$METHOD" = "retrotac" ]; then
    if [ -f .env ]; then
        set -a; source .env; set +a
    fi
    export HF_HOME=${HF_HOME:-/proj/berzelius-2026-62/users/x_steri/.cache/hf}
    export APPTAINERENV_HF_HOME="$HF_HOME"
    export APPTAINERENV_HF_TOKEN="${HF_TOKEN:-}"
    # Offline by default: fail loudly on a cache miss instead of hanging on a
    # network call the compute node cannot make. Set HF_OFFLINE=0 to allow it.
    export APPTAINERENV_HF_HUB_OFFLINE="${HF_OFFLINE:-1}"
fi

mkdir -p "$OUTPUT_DIR"

echo "node      : $(hostname) ($(uname -m))"
echo "method    : $METHOD  (gpu=$GPU, omp=${OMP_NUM_THREADS})"
echo "input     : $INPUT  [smiles col: $SMILES_COL]"
echo "output dir: $OUTPUT_DIR  (top $TOP_N, chunk $CHUNK_SIZE)"
[ "$GPU" = "1" ] && nvidia-smi --query-gpu=name --format=csv,noheader || true

GPU="$GPU" bash scripts/screening/run_screening.sh "$METHOD" \
    --input "$INPUT" \
    --smiles-col "$SMILES_COL" \
    --output-dir "$OUTPUT_DIR" \
    --top-n "$TOP_N" \
    --chunk-size "$CHUNK_SIZE" \
    --no-progress \
    "${SAVE_ALL[@]}" "${EXTRA[@]}" "$@"
