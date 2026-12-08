"""Score individual molecules with standard synthesizability/complexity metrics:
SA score, NP score, QED, a bundle of RDKit complexity descriptors (all
rule-based/deterministic), and SCScore (AI-based, learned from reaction
precedent). Every scorer is independently toggleable in
`config/scoring_config.toml`, grouped into `[rule_based.*]` and `[ai_based.*]`
sections.

Works on any CSV with a SMILES column -- not just data/routes/routes.csv. To
score the molecules *inside* a route (target, intermediates, building blocks)
and roll those up to one row per route, see
scripts/chem_route_scoring/route_scores.py instead, which calls the same
underlying scorers via `protac_synth.chem_scoring.scorer`.

Usage
-----
    python scripts/chem_mol_scoring/molecule_scores.py \\
        data/routes/routes.csv data/processed/chem_mol_scoring/routes_molecule_scores.csv

    # Different SMILES column, or just a dry run over the first N rows
    python scripts/chem_mol_scoring/molecule_scores.py \\
        data/routes/resolved_pool.csv out.csv --smiles-column SMILES --limit 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(_PROJECT_ROOT / "src"))

from protac_synth.chem_scoring.config import load_scoring_config  # noqa: E402
from protac_synth.chem_scoring.scorer import score_smiles_batch  # noqa: E402


def score_molecules_csv(in_path: Path, out_path: Path, smiles_column: str = "SMILES",
                        config_path: Optional[Path] = None, limit: Optional[int] = None) -> None:
    """Append chemistry score columns to every row of `in_path` and write `out_path`.

    Args:
        in_path: Input CSV containing at least `smiles_column`.
        out_path: Output CSV path (input columns + appended score columns).
        smiles_column: Name of the SMILES column in `in_path`.
        config_path: TOML scoring config; defaults to `config/scoring_config.toml`.
        limit: If set, score only the first N rows (for testing).
    """
    config_path = config_path or (_PROJECT_ROOT / "config" / "scoring_config.toml")
    config = load_scoring_config(config_path)

    df = pd.read_csv(in_path)
    if smiles_column not in df.columns:
        raise ValueError(f"column {smiles_column!r} not found in {in_path}; "
                         f"available columns: {list(df.columns)}")
    if limit:
        df = df.head(limit)

    scores_df = score_smiles_batch(df[smiles_column].tolist(), config, _PROJECT_ROOT,
                                   desc=f"scoring {in_path.name}")
    out_df = pd.concat([df.reset_index(drop=True), scores_df.reset_index(drop=True)], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    n_total = len(out_df)
    score_cols = [c for c in scores_df.columns if not c.startswith("desc_")]
    n_ok = int(out_df[score_cols[0]].notna().sum()) if score_cols else n_total
    print(f"scored {n_ok}/{n_total} molecules ({len(scores_df.columns)} score columns) -> {out_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("in_csv", type=Path)
    ap.add_argument("out_csv", type=Path, help="input columns + appended score columns")
    ap.add_argument("--smiles-column", default="SMILES", help="name of the SMILES column in in_csv")
    ap.add_argument("--config", type=Path, default=_PROJECT_ROOT / "config" / "scoring_config.toml",
                    help="TOML scoring config (default: %(default)s)")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N rows (for testing)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    score_molecules_csv(args.in_csv, args.out_csv, smiles_column=args.smiles_column,
                        config_path=args.config, limit=args.limit)


if __name__ == "__main__":
    main()
