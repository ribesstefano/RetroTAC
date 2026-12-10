"""
dedupe_routes.py
─────────────────
Collapses duplicate rows in a scored-routes CSV down to one row per unique
molecule, keyed on canonical SMILES.

Rows sharing a molecule typically come from independent route searches for it
(reruns, or the same molecule surfacing under different search configs), not
genuine repeats. They must be collapsed before any split: two copies of one
molecule sit at Tanimoto distance 0, so they inflate the row count a held-out
percentage is computed from and double-weight that molecule's label.

Keying on canonical SMILES, not the raw string, is what makes "duplicate" mean
the same molecule rather than the same spelling. A SMILES RDKit cannot parse
keeps its raw string as its key, so it is still deduplicated against an
identical spelling and never silently dropped -- dropping unparseable rows is
isolate_heldout.py's job, not this one's.

Which copy survives (--strategy)
--------------------------------
    random  (default) A uniform draw among the molecule's copies, seeded with
            --seed. This is the unbiased choice: taking the best of N
            independent searches makes a molecule's label a function of how many
            times it happened to be searched, so heavily-rerun molecules drift
            upward relative to once-searched ones and the label stops being
            comparable across the dataset. A molecule searched five times is not
            more synthesizable than the same molecule searched once. The draw is
            uniform over *all* copies, unresolved ones included: conditioning on
            "resolved" would reintroduce the same selection effect in weaker
            form.
    best    The original rule, kept for reproducing earlier runs: a row with a
            resolved route (--resolved-col == True) over one without, so a
            failed search never displaces a successful one, then the highest
            --target-col among the remaining ties.

Either way the printed report compares the two rules' target means and says how
many molecules they disagree on, since that difference propagates into every
downstream model.

Usage
-----
    python scripts/dataset/dedupe_routes.py data/sets/routes_train_val.csv \\
        --smiles-col smiles --resolved-col resolved --target-col synthesizability \\
        --strategy random --seed 42 \\
        --output data/sets/routes_train_val_deduped.csv

Arguments:
    input_csv       Input CSV to deduplicate.
    --smiles-col    SMILES column identifying duplicate molecules
                    (default: "smiles"); canonicalized to form the key.
    --resolved-col  Boolean column, True where a route was found
                    (default: "resolved"). Drives --strategy best; reporting
                    only under --strategy random.
    --target-col    Numeric target column: the tie-break under --strategy best,
                    and reported before/after the collapse either way
                    (default: "synthesizability").
    --strategy      Which copy to keep: "random" (uniform seeded draw, the
                    default) or "best" (resolved route first, then highest
                    --target-col -- the original rule).
    --seed          Random seed for the survivor draw (default: 42).
    --output        Output CSV path (default: "<input_csv stem>_deduped.csv"
                    next to input_csv).
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

#: Survivor-selection strategies; "random" is the default and the unbiased one.
STRATEGIES = ("random", "best")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input_csv", type=str, help="Input CSV to deduplicate.")
    p.add_argument(
        "--smiles-col",
        type=str,
        default="smiles",
        help="SMILES column identifying duplicate molecules; canonicalized to form the key.",
    )
    p.add_argument(
        "--resolved-col",
        type=str,
        default="resolved",
        help="Boolean column, True where a route was found. Drives --strategy best.",
    )
    p.add_argument(
        "--target-col",
        type=str,
        default="synthesizability",
        help="Numeric target column: the tie-break under --strategy best, reported either way.",
    )
    p.add_argument(
        "--strategy",
        type=str,
        choices=list(STRATEGIES),
        default="random",
        help="Which copy to keep: random (uniform seeded draw, default) or best "
        "(resolved first, then highest --target-col -- the original rule).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for the survivor draw (default: 42).")
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path (default: '<input_csv stem>_deduped.csv' next to input_csv).",
    )
    return p.parse_args()


def canonical_keys(values: pd.Series) -> pd.Series:
    """Map a SMILES column to canonical-SMILES dedupe keys, parsing each spelling once.

    Args:
        values: SMILES Series; NaN and unparseable entries tolerated.

    Returns:
        Series of keys aligned to *values*' index. An unparseable or missing SMILES
        keeps its original value as its key, so it still collapses against an identical
        spelling instead of being dropped or merged with every other unparseable row.
    """
    mapping = {}
    for smi in values.dropna().unique():
        mol = Chem.MolFromSmiles(str(smi))
        mapping[smi] = Chem.MolToSmiles(mol) if mol is not None else smi
    return values.map(mapping)


def _resolved_flags(values: pd.Series) -> pd.Series:
    """Read a resolved column as booleans.

    Compared as a lowercased string rather than relied on for a bool dtype, since a CSV
    round-trip can leave it as "True"/"False" text instead.

    Args:
        values: The resolved column.

    Returns:
        Boolean Series aligned to *values*.
    """
    return values.astype(str).str.strip().str.lower().eq("true")


def dedupe_by_smiles(
    df: pd.DataFrame,
    smiles_col: str,
    seed: int,
    strategy: str = "random",
    resolved_col: Optional[str] = None,
    target_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Collapse duplicate molecules to one row each, by *strategy*.

    Both strategies reduce to "order the rows, then keep the first of each canonical
    key", differing only in the order: a seeded permutation for ``random``, which makes
    "first" a uniform draw among the copies, or resolved-then-score for ``best``. Output
    row order is the input's either way, so the seed governs *which* row survives and
    nothing else.

    Args:
        df: Input DataFrame.
        smiles_col: SMILES column identifying duplicate molecules.
        seed: Random seed for the survivor draw; unused under ``strategy="best"``.
        strategy: One of STRATEGIES.
        resolved_col: Boolean resolved column; required for ``strategy="best"``.
        target_col: Numeric tie-break column; required for ``strategy="best"``. NaN is
            treated as worse than any real value.

    Returns:
        ``(deduped_df, dropped_df, keys)``: the deduplicated DataFrame in the input's
        row order, the rows dropped as duplicates, and the per-row canonical key (for
        reporting; aligned to *df*).

    Raises:
        ValueError: If *strategy* is unknown, or ``best`` is asked for without
            *resolved_col* and *target_col*.
    """
    keys = canonical_keys(df[smiles_col])

    if strategy == "random":
        order = np.random.default_rng(seed).permutation(len(df))
        ranked_keys = keys.iloc[order]
    elif strategy == "best":
        if resolved_col is None or target_col is None:
            raise ValueError("--strategy best needs both a resolved column and a target column.")
        # The original rule: resolved routes first, then the highest target among ties.
        ranked = df.assign(_key=keys, _resolved_priority=_resolved_flags(df[resolved_col])).sort_values(
            by=["_key", "_resolved_priority", target_col],
            ascending=[True, False, False],
            na_position="last",
            kind="stable",
        )
        ranked_keys = ranked["_key"]
    else:
        raise ValueError(f"Unknown strategy '{strategy}'; expected one of {STRATEGIES}.")

    keep_index = ranked_keys.index[~ranked_keys.duplicated(keep="first")]
    deduped = df.loc[sorted(keep_index)]
    dropped = df.drop(index=keep_index)
    return deduped, dropped, keys


def describe_selection_bias(
    df: pd.DataFrame,
    keys: pd.Series,
    deduped: pd.DataFrame,
    target_col: str,
    resolved_col: Optional[str],
) -> str:
    """Quantify what the achieved selection costs relative to the best-score rule.

    The ``best`` rule biases a molecule's label upward with the number of times it was
    searched. This reports the two rules' target means side by side so that bias is
    visible as a number rather than an argument, plus how many molecules the rules can
    actually disagree on.

    Args:
        df: The full input DataFrame.
        keys: Per-row canonical key, aligned to *df*.
        deduped: The surviving rows.
        target_col: Numeric target column to summarize.
        resolved_col: Boolean resolved column, or None if absent from *df*.

    Returns:
        Human-readable report string.
    """
    grouped = df[target_col].groupby(keys)
    best_mean = grouped.max().mean()
    kept_mean = deduped[target_col].mean()
    lines = [
        f"  '{target_col}' mean of the kept rows: {kept_mean:.6f}",
        f"  '{target_col}' mean the best-score rule gives: {best_mean:.6f} (+{best_mean - kept_mean:.6f})",
        f"  Molecule-level mean over all copies: {grouped.mean().mean():.6f}",
    ]

    # How often a molecule's copies disagree at all: only those can be chosen differently.
    n_varying = int((grouped.nunique(dropna=False) > 1).sum())
    lines.append(f"  Molecules whose copies carry more than one distinct target value: {n_varying}")

    if resolved_col is not None:
        # The cost the resolved-first rule prevents: a failed search kept even though a
        # successful one for the same molecule was available.
        any_resolved = _resolved_flags(df[resolved_col]).groupby(keys).any()
        kept_unresolved = ~_resolved_flags(deduped[resolved_col])
        kept_keys = keys.loc[deduped.index]
        displaced = int((kept_unresolved & kept_keys.map(any_resolved).fillna(False)).sum())
        lines.append(
            f"  Molecules where an unresolved route was kept although a resolved copy existed: "
            f"{displaced} (--strategy best prevents these)"
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_csv)
    for col in (args.smiles_col, args.target_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {args.input_csv}. Available: {df.columns.tolist()}")
    # Required by --strategy best, reporting-only otherwise, so a missing column is only
    # fatal in the former case.
    resolved_col = args.resolved_col if args.resolved_col in df.columns else None
    if resolved_col is None:
        if args.strategy == "best":
            raise ValueError(
                f"--strategy best needs --resolved-col '{args.resolved_col}', "
                f"absent from {args.input_csv}. Available: {df.columns.tolist()}"
            )
        print(f"WARNING: --resolved-col '{args.resolved_col}' not in the input; skipping that part of the report.")

    print(f"Loaded {len(df)} rows from {args.input_csv}")

    deduped, dropped, keys = dedupe_by_smiles(
        df, args.smiles_col, args.seed, args.strategy, resolved_col, args.target_col
    )
    print(
        f"Keyed on canonical SMILES: {keys.nunique()} unique molecules "
        f"({df[args.smiles_col].nunique()} unique raw '{args.smiles_col}' strings)."
    )
    seed_note = f", seed={args.seed}" if args.strategy == "random" else ""
    print(
        f"Strategy '{args.strategy}'{seed_note}: removed {len(dropped)} duplicate rows "
        f"-> {len(deduped)} rows remain."
    )
    if len(dropped):
        sizes = keys.value_counts()
        print(f"  Largest duplicate group: {int(sizes.max())} copies; {int((sizes > 1).sum())} molecules repeated.")
        print(describe_selection_bias(df, keys, deduped, args.target_col, resolved_col))

    output_path = (
        Path(args.output) if args.output else Path(args.input_csv).with_name(f"{Path(args.input_csv).stem}_deduped.csv")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    deduped.to_csv(output_path, index=False)
    print(f"Saved → {output_path}")


if __name__ == "__main__":
    main()
