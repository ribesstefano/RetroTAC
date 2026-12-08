"""Score whole retrosynthetic routes from data/routes/routes.csv (or a
similarly-shaped CSV): structural route metrics, the existing HAC-weighted
stock-availability score, and every molecule-level score from
scripts/chem_mol_scoring/molecule_scores.py rolled up (mean/median/min/max/std)
across the molecules that make up each route.

Reuses `protac_synth.route_parsing` (the same route-cell parser as
scripts/llm_scoring/) so a "route" here means exactly what it means there:
`{depth: [[reaction_smiles, metadata], ...], ...}`, `=>` is product => precursors.

Toggle individual scores and aggregation groups in config/scoring_config.toml
(`[route.*]` sections); the molecule-level scorers rolled up per route are the
same `[rule_based.*]`/`[ai_based.*]` sections used by molecule_scores.py.

Usage
-----
    python scripts/chem_route_scoring/route_scores.py \\
        data/routes/routes.csv data/processed/chem_route_scoring/routes_scored.csv

    # Default input is data/routes/routes.csv, so this also works:
    python scripts/chem_route_scoring/route_scores.py out.csv --limit 100

    # Also dump the deduplicated per-molecule score lookup used for the rollup
    python scripts/chem_route_scoring/route_scores.py out.csv --molecule-output mols.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(_PROJECT_ROOT / "src"))

from protac_synth.chem_scoring.config import ScoringConfig, load_scoring_config  # noqa: E402
from protac_synth.chem_scoring.scorer import score_smiles_batch  # noqa: E402
from protac_synth.retro_scores.hac_score import compute_hac_weighted_score  # noqa: E402
from protac_synth.route_parsing import ParsedRoute, parse_route_row  # noqa: E402

logger = logging.getLogger(__name__)


def _group_smiles(pr: ParsedRoute, group: str) -> List[str]:
    """SMILES belonging to one tagged role within a parsed route.

    Reads ParsedRoute fields directly rather than `pr.tag_to_smiles`, which is
    left empty for `resolved=False` rows (no route found) even though
    `pr.target` is always known -- every group below degrades gracefully to
    "just the target" (or empty) for those rows instead of silently dropping them.
    """
    target = [pr.target] if pr.target else []
    intermediates = [r.product for r in pr.reactions]
    building_blocks = list(pr.building_blocks)
    unresolved = list(pr.unresolved_leaves)

    groups = {
        "all": target + intermediates + building_blocks + unresolved,
        "target": target,
        "intermediate": intermediates,
        "building_block": building_blocks,
        "unresolved": unresolved,
    }
    if group not in groups:
        logger.warning("Unknown aggregation group %r in scoring_config.toml; skipping", group)
        return []
    return groups[group]


def _structural_metrics(pr: ParsedRoute) -> Dict[str, Any]:
    """Cheap, chemistry-free metrics read straight off the parsed route graph."""
    n_steps = len(pr.reactions)
    n_bbs = len(pr.building_blocks)
    return {
        "route_resolved": pr.resolved,
        "route_resolved_depth": pr.resolved_depth,
        "route_in_stock": pr.in_stock,
        "route_n_steps": n_steps,
        "route_max_depth": max((r.depth for r in pr.reactions), default=0),
        "route_n_building_blocks": n_bbs,
        "route_n_unresolved_leaves": len(pr.unresolved_leaves),
        # Approximate convergence: building blocks introduced per step. >1
        # means multiple branches merge (convergent); ~1 means a mostly linear
        # route. A cheap proxy, NOT the literature longest-linear-sequence metric.
        "route_convergence": (n_bbs / n_steps) if n_steps > 0 else (1.0 if pr.in_stock else None),
    }


def _hac_weighted_score(pr: ParsedRoute, alpha: float, max_route_length: int) -> Optional[float]:
    """Reuse the project's HAC-weighted stock-availability score for one route.

    Returns None (not 0.0) when no route exists at all (`resolved is False`
    with zero reactions), since that is "not applicable" rather than "a route
    was found and nothing in it is in stock" -- conflating the two would
    corrupt any downstream averaging over this column.
    """
    if not pr.reactions and not pr.in_stock:
        return None
    precursors = (
        [{"precursor_smiles": bb, "in_stock": True} for bb in pr.building_blocks] +
        [{"precursor_smiles": u, "in_stock": False} for u in pr.unresolved_leaves]
    )
    return compute_hac_weighted_score(
        precursors, route_length=len(pr.reactions), alpha=alpha, max_route_length=max_route_length)


def _aggregate_group(smiles_in_group: List[str], score_lookup: Dict[str, Dict[str, Any]],
                     score_columns: List[str], methods: List[str]) -> Dict[str, Optional[float]]:
    """Roll up per-molecule scores for one route/group into summary statistics."""
    values_by_col: Dict[str, List[float]] = {c: [] for c in score_columns}
    for smi in smiles_in_group:
        row = score_lookup.get(smi)
        if not row:
            continue
        for c in score_columns:
            v = row.get(c)
            if v is not None:
                values_by_col[c].append(v)

    agg_funcs = {"mean": np.mean, "median": np.median, "min": np.min, "max": np.max, "std": np.std}
    out: Dict[str, Optional[float]] = {}
    for c, values in values_by_col.items():
        for method in methods:
            func = agg_funcs.get(method)
            if func is None:
                logger.warning("Unknown aggregation method %r in scoring_config.toml; skipping", method)
                continue
            out[f"{c}_{method}"] = float(func(values)) if values else None
    return out


def score_routes_csv(in_path: Path, out_path: Path, config_path: Optional[Path] = None,
                     molecule_output: Optional[Path] = None, limit: Optional[int] = None) -> None:
    """Score every route in `in_path` and write `out_path` with appended columns.

    Args:
        in_path: Routes CSV shaped like data/routes/routes.csv (needs SMILES,
            resolved, route, BBs, resolved_depth columns; see
            `protac_synth.route_parsing.parse_route_row`).
        out_path: Output CSV path (input columns + appended `route_*` /
            `route_hac_weighted_score` / `<group>_<score>_<method>` columns).
        config_path: TOML scoring config; defaults to config/scoring_config.toml.
        molecule_output: If given, also write the deduplicated per-molecule
            score lookup table used for the rollup (useful for debugging).
        limit: If set, score only the first N routes (for testing).
    """
    config_path = config_path or (_PROJECT_ROOT / "config" / "scoring_config.toml")
    config: ScoringConfig = load_scoring_config(config_path)

    df = pd.read_csv(in_path)
    if limit:
        df = df.head(limit)

    parsed = [parse_route_row(row) for row in tqdm(df.to_dict("records"), desc="parsing routes")]

    molecule_rows: List[Dict[str, Any]] = []
    if config.route_aggregation.enabled:
        all_smiles = sorted({smi for pr in parsed for smi in _group_smiles(pr, "all")})
        scores_df = score_smiles_batch(all_smiles, config, _PROJECT_ROOT, desc="scoring route molecules")
        scores_df.insert(0, "SMILES", all_smiles)
        score_lookup = scores_df.set_index("SMILES").to_dict("index")
        score_columns = [c for c in scores_df.columns if c != "SMILES"]
        molecule_rows = scores_df.to_dict("records")
    else:
        all_smiles, score_lookup, score_columns = [], {}, []

    out_rows: List[Dict[str, Any]] = []
    for pr in tqdm(parsed, desc="scoring routes"):
        row: Dict[str, Any] = {}
        if config.route_structural.enabled:
            row.update(_structural_metrics(pr))
        if config.route_hac_weighted.enabled:
            row["route_hac_weighted_score"] = _hac_weighted_score(
                pr, alpha=config.route_hac_weighted.alpha,
                max_route_length=config.route_hac_weighted.max_route_length)
        if config.route_aggregation.enabled:
            for group in config.route_aggregation.groups:
                agg = _aggregate_group(_group_smiles(pr, group), score_lookup, score_columns,
                                       config.route_aggregation.methods)
                row.update({f"{group}_{k}": v for k, v in agg.items()})
        out_rows.append(row)

    out_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(out_rows)], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    n_resolved = int(out_df["route_resolved"].fillna(False).sum()) if "route_resolved" in out_df else 0
    print(f"scored {len(out_df)} routes ({n_resolved} resolved, "
          f"{len(all_smiles)} unique molecules) -> {out_path}")

    if molecule_output:
        molecule_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(molecule_rows).to_csv(molecule_output, index=False)
        print(f"per-molecule score lookup -> {molecule_output}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("in_csv", type=Path, nargs="?",
                    default=_PROJECT_ROOT / "data" / "routes" / "routes.csv",
                    help="routes CSV (default: %(default)s)")
    ap.add_argument("out_csv", type=Path,
                    help="input columns + appended route_* / score rollup columns")
    ap.add_argument("--config", type=Path, default=_PROJECT_ROOT / "config" / "scoring_config.toml",
                    help="TOML scoring config (default: %(default)s)")
    ap.add_argument("--molecule-output", type=Path, default=None,
                    help="also write the deduplicated per-molecule score lookup table here")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N routes (for testing)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    score_routes_csv(args.in_csv, args.out_csv, config_path=args.config,
                     molecule_output=args.molecule_output, limit=args.limit)


if __name__ == "__main__":
    main()
