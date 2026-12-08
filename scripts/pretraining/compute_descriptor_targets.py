"""
compute_descriptor_targets.py
─────────────────────────────
Computes the descriptor target matrix that `scripts/pretraining/
pretrain_chemeleon.py` regresses the CheMeleon encoder onto, and caches it as an
`.npz` next to the pool.

Why this is a separate script
-----------------------------
RDKit's 208-descriptor block costs ~50 ms on a 70-heavy-atom PROTAC, so the
matrix has to be computed in parallel to be practical -- but doing it from
inside the training script does not work. `ProcessPoolExecutor` uses the spawn
start method on macOS, so every worker re-imports the parent script, and the
training script imports torch, chemprop and lightning at module level. Eleven
workers racing through that import were observed to die and leave the parent
blocked on the result queue forever. This script imports nothing heavier than
RDKit and pandas, so its workers start in well under a second.

It is also the natural split for a cluster: this step is pure CPU and belongs on
a login node, while the fit that consumes the cache wants a GPU.

Usage
-----
    python scripts/pretraining/compute_descriptor_targets.py \\
        --pool-csv data/pretraining/pretraining_pool.csv \\
        --max-mols 20000

The `--pool-csv`, `--max-mols` and `--seed` triple must match the training run
exactly: the subsample is drawn with the same pandas call and the cache stores
the molecule list it was computed from, so `pretrain_chemeleon.py` recomputes
rather than silently using a mismatched matrix.

Arguments:
    --pool-csv     Pretraining pool CSV (column --smiles-col).
    --smiles-col   SMILES column in the pool (default: "smiles").
    --max-mols     Subsample the pool to this many molecules.
    --seed         Seed for the subsample.
    --cache-dir    Where to write the cache.
    --n-jobs       Worker processes (-1 = one per CPU).
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from pool_cache import cache_path_for, select_pool

from retrotac.chem_utils import compute_descriptors, papply, sanitize_matrix, smiles_to_mol
from retrotac.descriptor_names import DESCRIPTOR_NAMES

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--pool-csv", default="data/pretraining/pretraining_pool.csv")
    p.add_argument("--smiles-col", default="smiles")
    p.add_argument("--max-mols", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default="data/pretraining/cache")
    p.add_argument("--n-jobs", type=int, default=-1)
    return p.parse_args()


def descriptor_row(smiles: str) -> np.ndarray:
    """Compute the RDKit descriptor vector for one standardized SMILES.

    Module-level (not a closure) so ``papply`` can ship it to worker processes.

    Args:
        smiles: Standardized SMILES string.

    Returns:
        Float32 array of length ``len(DESCRIPTOR_NAMES)``; all-NaN if the SMILES
        does not parse.
    """
    return compute_descriptors(smiles_to_mol(smiles))


def main() -> None:
    """Compute the descriptor target matrix and write it to the cache."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    smiles = select_pool(
        pd.read_csv(args.pool_csv, usecols=[args.smiles_col]),
        args.smiles_col,
        args.max_mols,
        args.seed,
    )
    logger.info("pool: %d molecules from %s", len(smiles), args.pool_csv)

    rows = papply(
        smiles, descriptor_row, "Computing descriptor targets", n_jobs=args.n_jobs
    )
    X = sanitize_matrix(np.vstack(rows.to_numpy()))

    out = cache_path_for(Path(args.cache_dir), args.pool_csv, len(smiles), args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, smiles=smiles.to_numpy())
    logger.info(
        "wrote %s: %d molecules x %d descriptors", out, X.shape[0], X.shape[1]
    )
    logger.info("%d descriptor names", len(DESCRIPTOR_NAMES))


if __name__ == "__main__":
    main()
