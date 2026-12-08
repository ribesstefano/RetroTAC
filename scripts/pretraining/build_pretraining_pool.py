"""
build_pretraining_pool.py
─────────────────────────
Builds the label-free SMILES pool used to continue CheMeleon's pretraining on
PROTAC chemical space (see scripts/pretraining/pretrain_chemeleon.py).

The pool is drawn from the enumerated PROTAC library's own train/validation/test
splits -- `data/protac_splitter_enumerated_smiles/dataset-synthetic-*.csv`,
column "PROTAC SMILES". Those three files hold ~1.3M combinatorially enumerated
PROTACs and carry no synthesizability label, which is exactly what a continued
*pretraining* stage wants.

Every SMILES is standardized with `retrotac.chem_utils.std_smiles` (largest
fragment, neutralize, canonical isomeric SMILES) -- the same helper the
surrogate's feature pipeline uses, so pool membership is decided in the same
chemical identity space as everything else in the repo. Molecules that fail to
standardize are dropped.

The pool is then made disjoint from the *labelled* data: any molecule whose
standardized SMILES also appears in `data/routes/routes.csv` is removed. That
file is the superset of the train/val/test route splits under `data/sets/`, so
subtracting it keeps the held-out test set clean -- the backbone never sees a
molecule it will later be evaluated on, not even unlabelled.

Usage
-----
    python scripts/pretraining/build_pretraining_pool.py \\
        --output data/pretraining/pretraining_pool.csv

Arguments:
    --input-csv        Pool source CSV(s); repeatable. Defaults to the three
                       enumerated-library splits.
    --smiles-col       SMILES column in the pool sources
                       (default: "PROTAC SMILES").
    --exclude-csv      CSV(s) whose molecules must not appear in the pool;
                       repeatable (default: data/routes/routes.csv).
    --exclude-col      SMILES column in the exclusion CSVs (default: "smiles").
    --output           Output CSV path.
    --n-jobs           Worker processes for standardization (-1 = one per CPU).
    --max-mols         Keep at most this many pool molecules (random subsample,
                       applied after deduplication and exclusion).
    --seed             Seed for the --max-mols subsample.
"""

import argparse
import logging
from pathlib import Path
from typing import List, Set

import pandas as pd

from retrotac.chem_utils import papply, std_smiles

logger = logging.getLogger(__name__)

#: The enumerated PROTAC library's own train/validation/test splits.
DEFAULT_INPUTS = (
    "data/protac_splitter_enumerated_smiles/dataset-synthetic-train.csv",
    "data/protac_splitter_enumerated_smiles/dataset-synthetic-validation.csv",
    "data/protac_splitter_enumerated_smiles/dataset-synthetic-test.csv",
)

#: Labelled routes to subtract; superset of the splits under data/sets/.
DEFAULT_EXCLUDES = ("data/routes/routes.csv",)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--input-csv",
        action="append",
        default=None,
        help="Pool source CSV; repeatable. Defaults to the three enumerated-library splits.",
    )
    p.add_argument(
        "--smiles-col",
        default="PROTAC SMILES",
        help="SMILES column in the pool sources.",
    )
    p.add_argument(
        "--exclude-csv",
        action="append",
        default=None,
        help="CSV whose molecules must not appear in the pool; repeatable.",
    )
    p.add_argument(
        "--exclude-col", default="smiles", help="SMILES column in the exclusion CSVs."
    )
    p.add_argument(
        "--output",
        default="data/pretraining/pretraining_pool.csv",
        help="Output CSV path.",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Worker processes for standardization (-1 = one per CPU).",
    )
    p.add_argument(
        "--max-mols",
        type=int,
        default=None,
        help="Keep at most this many pool molecules (random subsample).",
    )
    p.add_argument("--seed", type=int, default=42, help="Seed for the subsample.")
    return p.parse_args()


def standardized_frame(
    paths: List[str], smiles_col: str, n_jobs: int
) -> pd.DataFrame:
    """Read SMILES from several CSVs and standardize them.

    Args:
        paths: CSV paths to read.
        smiles_col: Column holding the SMILES in each CSV.
        n_jobs: Worker processes passed to ``papply``.

    Returns:
        DataFrame with columns ``smiles`` (standardized) and ``source`` (the
        input file's stem). Rows whose SMILES failed to standardize are kept as
        NaN so the caller can count them.
    """
    frames = []
    for path in paths:
        df = pd.read_csv(path, usecols=[smiles_col])
        logger.info("%s: %d rows", path, len(df))
        frames.append(
            pd.DataFrame(
                {"raw": df[smiles_col], "source": Path(path).stem}
            )
        )
    pool = pd.concat(frames, ignore_index=True)
    pool["smiles"] = papply(
        pool["raw"], std_smiles, "Standardizing pool", n_jobs=n_jobs
    )
    return pool


def excluded_smiles(paths: List[str], smiles_col: str, n_jobs: int) -> Set[str]:
    """Standardize the molecules that must be kept out of the pool.

    Args:
        paths: CSV paths to read.
        smiles_col: Column holding the SMILES in each CSV.
        n_jobs: Worker processes passed to ``papply``.

    Returns:
        Set of standardized SMILES.
    """
    raw = pd.concat(
        [pd.read_csv(path, usecols=[smiles_col])[smiles_col] for path in paths],
        ignore_index=True,
    )
    logger.info("exclusion set: %d rows across %d file(s)", len(raw), len(paths))
    std = papply(raw.drop_duplicates(), std_smiles, "Standardizing exclusions", n_jobs=n_jobs)
    return set(std.dropna())


def main() -> None:
    """Build the pretraining pool and write it to --output."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    inputs = args.input_csv or list(DEFAULT_INPUTS)
    excludes = args.exclude_csv or list(DEFAULT_EXCLUDES)

    pool = standardized_frame(inputs, args.smiles_col, args.n_jobs)
    n_read = len(pool)
    n_failed = int(pool["smiles"].isna().sum())
    pool = pool.dropna(subset=["smiles"])

    # Keep the first source a molecule was seen in, so `source` stays meaningful.
    pool = pool.drop_duplicates(subset=["smiles"], keep="first")
    n_unique = len(pool)

    holdout = excluded_smiles(excludes, args.exclude_col, args.n_jobs)
    overlap = pool["smiles"].isin(holdout)
    n_overlap = int(overlap.sum())
    pool = pool.loc[~overlap]

    if args.max_mols is not None and len(pool) > args.max_mols:
        pool = pool.sample(n=args.max_mols, random_state=args.seed)
        logger.info("subsampled to --max-mols=%d", args.max_mols)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool[["smiles", "source"]].to_csv(out, index=False)

    logger.info(
        "read %d -> %d standardized (%d failed) -> %d unique -> "
        "%d after removing %d labelled-set overlaps",
        n_read,
        n_read - n_failed,
        n_failed,
        n_unique,
        len(pool),
        n_overlap,
    )
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
