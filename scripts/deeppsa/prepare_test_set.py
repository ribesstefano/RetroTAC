"""prepare_test_set.py
=====================
Builds a held-out test set shared between RetroTAC and DeepPSA
(Zhang-Ran-0119/DeepPSA, see apptainer/deeppsa.def) for a fair head-to-head
comparison: any molecule DeepPSA saw during its own training would give it an
unfair advantage, so this script standardizes SMILES on both sides and drops
every RetroTAC held-out molecule that also appears in DeepPSA's training set.
Duplicate SMILES within the held-out set itself are also collapsed to one row
each, so every molecule in the output is scored exactly once.

Optionally, pass `--caruana-selection` pointing at `caruana_selection_smiles.csv`
(written by `scripts/models/evaluation.py`'s `run_ensemble_strategies`) to also
drop the rows that were used to fit the Caruana ensemble weights: RetroTAC's
ensemble "saw" those rows during weight fitting, so scoring on them would
inflate its side of the comparison. Matching is on standardized SMILES, like
the DeepPSA-overlap filter. It runs *after* that filter, so a molecule in both
sets is counted once, under the DeepPSA overlap.

Needs rdkit/pandas -- run inside apptainer/training.sif (see CLAUDE.md
"Containers"):
    apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \\
        python scripts/deeppsa/prepare_test_set.py

Usage
-----
    python scripts/deeppsa/prepare_test_set.py \\
        --held-out data/sets/routes_test.csv \\
        --deeppsa-train data/deeppsa/deeppsa_train.csv \\
        --caruana-selection outputs/results/results_20261109_162105/caruana_selection_smiles.csv \\
        --output-dir data/deeppsa/shared_test_set
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from retrotac.chem_utils import std_smiles

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

_STD_COL = "_std_smiles"


def prepare_test_set(held_out_path: Path, deeppsa_train_path: Path, output_dir: Path,
                     smiles_col: str = "smiles", caruana_selection_path: Optional[Path] = None) -> None:
    """Build the RetroTAC/DeepPSA shared test set and write it + stats to disk.

    Standardizes `smiles_col` on both inputs via `retrotac.chem_utils.std_smiles`,
    drops held-out rows that fail standardization (their overlap with DeepPSA's
    training set can't be verified), collapses duplicate standardized SMILES
    within the held-out set to one row each, drops any row whose standardized
    SMILES also appears in DeepPSA's training set, and finally -- when
    `caruana_selection_path` is given -- drops any remaining row whose
    standardized SMILES appears in the Caruana selection.

    Args:
        held_out_path: Our held-out test CSV (must have `smiles_col`).
        deeppsa_train_path: DeepPSA's training CSV (must have `smiles_col`).
        output_dir: Directory to write `shared_test_set.csv`,
            `excluded_overlap.csv`, `excluded_caruana_selection.csv` (empty when
            no selection is given) and `stats.json` into (created if missing).
        smiles_col: SMILES column name, shared by both inputs.
        caruana_selection_path: Optional `caruana_selection_smiles.csv` written
            by `scripts/models/evaluation.py`'s `run_ensemble_strategies` --
            always has a `smiles` column (that CSV's schema is fixed by its
            writer, independent of `smiles_col`). Its SMILES are standardized
            before matching.
    """
    held_out = pd.read_csv(held_out_path)
    deeppsa_train = pd.read_csv(deeppsa_train_path)

    n_held_out_total = len(held_out)
    n_deeppsa_train_total = len(deeppsa_train)

    held_out[_STD_COL] = held_out[smiles_col].apply(std_smiles)
    deeppsa_train[_STD_COL] = deeppsa_train[smiles_col].apply(std_smiles)

    failed_std = held_out[_STD_COL].isna()
    n_failed_standardization = int(failed_std.sum())
    held_out = held_out[~failed_std].copy()

    n_deeppsa_train_failed = int(deeppsa_train[_STD_COL].isna().sum())
    deeppsa_smiles_set = set(deeppsa_train[_STD_COL].dropna())
    n_deeppsa_train_unique = len(deeppsa_smiles_set)

    is_dup = held_out[_STD_COL].duplicated(keep="first")
    n_duplicates_removed = int(is_dup.sum())
    held_out = held_out[~is_dup].copy()
    n_held_out_after_dedup = len(held_out)

    held_out_std_set = set(held_out[_STD_COL])
    is_overlap = held_out[_STD_COL].isin(deeppsa_smiles_set)
    n_overlap_removed = int(is_overlap.sum())
    overlap_std_set = set(held_out.loc[is_overlap, _STD_COL])
    excluded_overlap = held_out.loc[is_overlap].drop(columns=_STD_COL)
    # Keep `_STD_COL` until after the Caruana filter below, which matches on it.
    held_out = held_out.loc[~is_overlap]
    n_after_deeppsa_filter = len(held_out)

    # Caruana selection: rows RetroTAC's ensemble weights were fitted on. Applied
    # after the DeepPSA filter so each dropped row is attributed to exactly one
    # reason and `n_removed_overlap_with_deeppsa_train` keeps its original meaning.
    caruana_stats: dict = {}
    if caruana_selection_path is not None:
        selection = pd.read_csv(caruana_selection_path)
        selection_std = selection["smiles"].apply(std_smiles)
        n_selection_failed = int(selection_std.isna().sum())
        selection_smiles_set = set(selection_std.dropna())

        is_selected = held_out[_STD_COL].isin(selection_smiles_set)
        # Selection molecules that remove nothing here: either already dropped as
        # DeepPSA overlap (benign) or absent from the held-out set altogether
        # (suggests the wrong selection file, or a held-out CSV other than the
        # one it was built from).
        caruana_stats = {
            "caruana_selection_input": str(caruana_selection_path),
            "n_caruana_selection_total": len(selection),
            "n_caruana_selection_failed_standardization": n_selection_failed,
            "n_caruana_selection_unique_standardized": len(selection_smiles_set),
            "n_caruana_selection_already_removed_as_deeppsa_overlap": len(selection_smiles_set & overlap_std_set),
            "n_caruana_selection_not_in_held_out": len(selection_smiles_set - held_out_std_set),
            "n_removed_caruana_selection": int(is_selected.sum()),
        }
    else:
        is_selected = pd.Series(False, index=held_out.index)
    n_caruana_removed = int(is_selected.sum())
    excluded_caruana = held_out.loc[is_selected].drop(columns=_STD_COL)
    shared_test_set = held_out.loc[~is_selected].drop(columns=_STD_COL)
    # DeepPSA's data loader requires a `labels` column even for pure inference;
    # -1 marks it as a dummy (no real label, not one of DeepPSA's 0/1 classes).
    shared_test_set["labels"] = -1

    output_dir.mkdir(parents=True, exist_ok=True)
    shared_path = output_dir / "shared_test_set.csv"
    excluded_path = output_dir / "excluded_overlap.csv"
    excluded_caruana_path = output_dir / "excluded_caruana_selection.csv"
    stats_path = output_dir / "stats.json"

    shared_test_set.to_csv(shared_path, index=False)
    excluded_overlap.to_csv(excluded_path, index=False)
    # Always written (empty without --caruana-selection) so a stale file from an
    # earlier run with a selection can never sit next to a stats.json that
    # says no selection was applied.
    excluded_caruana.to_csv(excluded_caruana_path, index=False)

    overlap_fraction = n_overlap_removed / n_held_out_after_dedup if n_held_out_after_dedup else 0.0
    stats = {
        "held_out_input": str(held_out_path),
        "deeppsa_train_input": str(deeppsa_train_path),
        "n_held_out_total": n_held_out_total,
        "n_held_out_failed_standardization": n_failed_standardization,
        "n_held_out_duplicates_removed": n_duplicates_removed,
        "n_held_out_after_dedup": n_held_out_after_dedup,
        "n_deeppsa_train_total": n_deeppsa_train_total,
        "n_deeppsa_train_failed_standardization": n_deeppsa_train_failed,
        "n_deeppsa_train_unique_standardized": n_deeppsa_train_unique,
        "n_removed_overlap_with_deeppsa_train": n_overlap_removed,
        "overlap_fraction_of_deduped_held_out": overlap_fraction,
        "n_after_deeppsa_filter": n_after_deeppsa_filter,
        **caruana_stats,
        "n_shared_test_set": len(shared_test_set),
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    logger.info("held-out set: %d rows (%s)", n_held_out_total, held_out_path)
    logger.info("  -> %d dropped: failed SMILES standardization", n_failed_standardization)
    logger.info("  -> %d dropped: duplicate SMILES within held-out set", n_duplicates_removed)
    logger.info("  -> %d rows remain after dedup", n_held_out_after_dedup)
    logger.info("DeepPSA train set: %d rows, %d unique standardized SMILES (%s)",
                n_deeppsa_train_total, n_deeppsa_train_unique, deeppsa_train_path)
    logger.info("  -> %d dropped: seen in DeepPSA training data (%.1f%% overlap)",
                n_overlap_removed, overlap_fraction * 100)
    if caruana_selection_path is not None:
        logger.info("Caruana selection: %d rows, %d unique standardized SMILES (%s)",
                    caruana_stats["n_caruana_selection_total"],
                    caruana_stats["n_caruana_selection_unique_standardized"], caruana_selection_path)
        logger.info("  -> %d dropped: used to fit the Caruana ensemble weights", n_caruana_removed)
        if caruana_stats["n_caruana_selection_already_removed_as_deeppsa_overlap"]:
            logger.info("  (%d further selection molecules were already dropped as DeepPSA overlap)",
                        caruana_stats["n_caruana_selection_already_removed_as_deeppsa_overlap"])
        if caruana_stats["n_caruana_selection_not_in_held_out"]:
            logger.warning(
                "  WARNING: %d selection molecules match no row of the held-out set -- "
                "check --caruana-selection and --held-out come from the same evaluation run",
                caruana_stats["n_caruana_selection_not_in_held_out"])
    logger.info("shared test set: %d rows -> %s", len(shared_test_set), shared_path)
    logger.info("excluded-overlap rows written to %s", excluded_path)
    logger.info("excluded-Caruana-selection rows written to %s", excluded_caruana_path)
    logger.info("stats written to %s", stats_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the shared-test-set CLI.

    Returns:
        Parsed arguments namespace.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--held-out", type=Path, default=_PROJECT_ROOT / "data" / "sets" / "routes_test.csv",
                    help="our held-out test CSV (default: %(default)s)")
    ap.add_argument("--deeppsa-train", type=Path,
                    default=_PROJECT_ROOT / "data" / "deeppsa" / "deeppsa_train.csv",
                    help="DeepPSA's training CSV (default: %(default)s)")
    ap.add_argument("--output-dir", type=Path,
                    default=_PROJECT_ROOT / "data" / "deeppsa" / "shared_test_set",
                    help="output directory for the shared test set + stats (default: %(default)s)")
    ap.add_argument("--smiles-col", default="smiles",
                    help="SMILES column name, shared by both inputs (default: %(default)s)")
    ap.add_argument("--caruana-selection", type=Path, default=None,
                    help="optional caruana_selection_smiles.csv (written by scripts/models/"
                         "evaluation.py's run_ensemble_strategies); when given, held-out "
                         "rows whose standardized SMILES appear there (i.e. rows used to fit "
                         "the Caruana ensemble weights) are removed from the shared test set "
                         "(default: none)")
    return ap.parse_args()


def main() -> None:
    """CLI entry point: parse arguments and build the shared test set."""
    args = parse_args()
    prepare_test_set(args.held_out, args.deeppsa_train, args.output_dir, smiles_col=args.smiles_col,
                     caruana_selection_path=args.caruana_selection)


if __name__ == "__main__":
    main()
