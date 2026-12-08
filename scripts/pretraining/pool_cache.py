"""
pool_cache.py
─────────────
The two things `compute_descriptor_targets.py` and `pretrain_chemeleon.py` must
agree on exactly: which molecules a run uses, and where their descriptor matrix
is cached.

Kept in one place because the cache is only valid for the exact molecule list it
was computed from -- if the two scripts selected molecules differently, the
training run would regress the encoder onto another run's targets. Imported
flatly (``from pool_cache import ...``), as the rest of ``scripts/`` does.
"""

from pathlib import Path
from typing import Optional

import pandas as pd


def select_pool(
    df: pd.DataFrame, smiles_col: str, max_mols: Optional[int], seed: int
) -> pd.Series:
    """Pick the molecules a run trains on, deterministically.

    Args:
        df: Pool table as read from the pool CSV.
        smiles_col: Column holding the standardized SMILES.
        max_mols: Subsample to this many molecules; None keeps all of them.
        seed: Seed for the subsample.

    Returns:
        Series of SMILES with a fresh 0..n-1 index, so positional indices into
        it line up with the rows of the cached descriptor matrix.
    """
    pool = df.dropna(subset=[smiles_col]).drop_duplicates(subset=[smiles_col])
    if max_mols is not None and len(pool) > max_mols:
        pool = pool.sample(n=max_mols, random_state=seed)
    return pool[smiles_col].reset_index(drop=True)


def cache_path_for(
    cache_dir: Path, pool_csv: str, n_mols: int, seed: int
) -> Path:
    """Build the cache path for one (pool, size, seed) selection.

    Args:
        cache_dir: Directory holding the caches.
        pool_csv: Pool CSV path the selection came from.
        n_mols: Number of molecules selected.
        seed: Seed used for the subsample.

    Returns:
        ``.npz`` path. The three identifying values are in the filename so
        several run sizes can coexist; the molecule list itself is stored
        inside the file and re-checked on load.
    """
    return cache_dir / f"{Path(pool_csv).stem}_desc_n{n_mols}_s{seed}.npz"
