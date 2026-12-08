"""Audit the depth-inversion corner cases of Eq. 1 and cost out the fixes.

Companion to ``route_score_analysis.py``. That script characterises the score's
behaviour; this one answers the two questions the Q2 rebuttal exchange raises:

1. **Verification.** Per split (development = ``routes_train_val.csv``,
   held-out = ``routes_test.csv``), how many routes are one-step, how many hit
   the fallback balance ``B = neutral_balance``, how many are perfectly
   balanced two-step routes, how many are partial (a tree returned but not all
   leaves in stock), and how often a *deeper* route outscores a shallower one.

2. **Remedies.** Four candidate reformulations are re-scored over every route
   and compared with the shipped labels on three axes: how many labels move,
   Spearman/Kendall rank agreement, and how many cross-depth pairs stay
   inverted. Relabelling means retraining, so the churn matters as much as
   whether the pathology is gone.

The score under audit (``config/route_scoring.yaml``: w_lls = w_balance = 0.5,
w_coupling = 0, lls_max = 11, neutral_balance = 0.5) reduces to

    y = (L + B) / 2,   L = max(0, 1 - (D - 1) / 10)

where ``D`` is the longest linear sequence (LLS), *not* the tree's max depth --
the two differ on branched trees, and the manuscript's ``D`` is the LLS.

Candidate reformulations
------------------------
``current``
    the shipped score, for reference.
``fallback_one``
    ``neutral_balance = 1.0``: an unbranched route has no coupling to be
    unbalanced about, so it forfeits nothing. Touches only fallback routes.
``banded``
    ``y = L(D) - (1 - B) * half_gap`` with ``half_gap = 1 / (2 * (lls_max - 1))``.
    Balance modulates the score *inside* a depth band of width ``half_gap``,
    and consecutive bands cannot overlap, so depth strictly dominates.
``product``
    ``y = L * B`` -- conjunctive rather than additive.
``geometric``
    ``y = sqrt(L * B)`` -- conjunctive, less punitive than the product.

The empty-route tiers (purchasable -> ceiling, unsolved -> floor) are anchors
rather than structural scores and are left untouched by every variant.

Usage (from the repo root; needs pandas, numpy, scipy, pyyaml and RDKit)::

    python scripts/score_analysis/depth_inversion_audit.py
    python scripts/score_analysis/depth_inversion_audit.py \\
        --inputs data/sets/routes_train_val.csv:development \\
                 data/sets/routes_test.csv:held-out \\
        --output-dir outputs/score_analysis

Outputs in ``--output-dir``:
    depth_inversion_audit_report.txt   the report (also printed to stdout)
    depth_inversion_audit_routes.csv   one row per route, every variant's score
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORER_PATH = REPO_ROOT / "retro_scores" / "route_scores" / "route_tree_score.py"

# Balance is a mean of min/max heavy-atom ratios, so exact 1.0 is unreachable in
# floating point; treat anything this close to 1 as perfectly balanced.
BALANCE_TOL = 1e-9


def _load_scorer():
    """Import ``route_tree_score.py`` by path.

    ``import route_scores`` would run the package ``__init__``, which pulls in
    aizynthfinder (dropped project-wide); loading the file directly keeps the
    production scoring code without that import.
    """
    spec = importlib.util.spec_from_file_location("route_tree_score", SCORER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["route_tree_score"] = module
    spec.loader.exec_module(module)
    return module


rts = _load_scorer()


# ---------------------------------------------------------------------------
# Score variants
# ---------------------------------------------------------------------------
def _half_gap(cfg) -> float:
    """Half the spacing between consecutive length terms (the band half-width)."""
    return 1.0 / (2.0 * (cfg.lls_max - 1))


def variant_scores(lls: int, balance: float, fallback: bool, cfg) -> Dict[str, float]:
    """Score one route tree under every candidate reformulation.

    Args:
        lls: longest linear sequence of the tree (>= 1).
        balance: the route's fragment-balance term as the production scorer
            computed it (already the fallback value when ``fallback`` is True).
        fallback: True when the route has no step with 2+ reactants, so
            ``balance`` is ``neutral_balance`` rather than a measured value.
        cfg: the loaded :class:`ScoringConfig`.

    Returns:
        Mapping from variant name to score in [0, 1].
    """
    length = rts._length_term(lls, cfg)
    balance_one = 1.0 if fallback else balance
    return {
        "current": 0.5 * (length + balance),
        "fallback_one": 0.5 * (length + balance_one),
        "banded": max(0.0, length - (1.0 - balance_one) * _half_gap(cfg)),
        "product": length * balance,
        "geometric": math.sqrt(max(0.0, length * balance)),
    }


VARIANTS: Tuple[str, ...] = ("current", "fallback_one", "banded", "product", "geometric")


# ---------------------------------------------------------------------------
# Per-route decomposition
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def hac(smiles: str) -> int:
    """Cached heavy-atom count, via the scorer's own implementation."""
    return rts.heavy_atom_count(smiles)


def parse_route_cell(cell: Any) -> Dict[Any, Any]:
    """Return the route dict held in a CSV cell (``{}`` if absent or malformed)."""
    if isinstance(cell, dict):
        return cell
    if not isinstance(cell, str) or not cell.strip():
        return {}
    try:
        value = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def decompose(frame: pd.DataFrame, cfg, split: str) -> pd.DataFrame:
    """One row per input route: tier, terms, and every variant's score.

    Args:
        frame: a routes CSV already read into a DataFrame.
        cfg: the loaded :class:`ScoringConfig`.
        split: label carried into the ``split`` column of the result.

    Returns:
        A DataFrame with the score decomposition and one column per variant.
    """
    rows: List[Dict[str, Any]] = []
    for _index, row in frame.iterrows():
        route = parse_route_cell(row[cfg.route_col])
        resolved = bool(row[cfg.resolved_col])
        result = rts.score_route(resolved, route, cfg)
        record: Dict[str, Any] = {
            "split": split,
            "smiles": row.get(cfg.smiles_col),
            "resolved": resolved,
            "tier": result.tier,
            "stored_score": row.get("synthesizability", np.nan),
            "current_recomputed": result.synthesizability,
        }

        if result.metrics is None:
            # Empty-route anchors: no tree, so no variant changes them.
            record.update(
                has_tree=False, lls=np.nan, max_depth=np.nan, n_steps=np.nan,
                balance=np.nan, length_term=np.nan, n_coupling_steps=np.nan,
                uses_fallback=False, perfectly_balanced=False,
            )
            record.update({name: result.synthesizability for name in VARIANTS})
            rows.append(record)
            continue

        tree = rts.parse_route(route)
        metrics = result.metrics
        coupling_steps = [r for _p, r, _l, _d in tree.reactions if len(r) >= 2]
        fallback = len(coupling_steps) == 0
        record.update(
            has_tree=True,
            lls=int(metrics.lls),
            max_depth=int(metrics.max_depth),
            n_steps=int(metrics.n_steps),
            balance=metrics.fragment_balance,
            length_term=rts._length_term(metrics.lls, cfg),
            n_coupling_steps=len(coupling_steps),
            uses_fallback=fallback,
            perfectly_balanced=(not fallback)
            and metrics.fragment_balance >= 1.0 - BALANCE_TOL,
        )
        record.update(
            variant_scores(int(metrics.lls), metrics.fragment_balance, fallback, cfg)
        )
        rows.append(record)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Inversion counting
# ---------------------------------------------------------------------------
def inversion_stats(lls: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    """Count cross-depth pairs where the deeper route scores strictly higher.

    Pairs are counted per (shorter LLS, longer LLS) level pair with a sorted
    search rather than materialising O(n^2) pairs: there are at most ~11 levels,
    so this is ~55 sorted searches instead of 1.3e8 comparisons.

    Args:
        lls: longest linear sequence per route.
        score: score per route, aligned with ``lls``.

    Returns:
        ``n_pairs`` (all cross-level pairs), ``n_inverted``, ``frac_inverted``,
        and ``n_dominated`` -- routes beaten by at least one deeper route.
    """
    levels = sorted(set(int(value) for value in lls))
    by_level: Dict[int, np.ndarray] = {
        level: np.sort(score[lls == level]) for level in levels
    }

    n_pairs = 0
    n_inverted = 0
    dominated = np.zeros(len(score), dtype=bool)
    for short in levels:
        short_mask = lls == short
        short_scores = score[short_mask]
        # A short route is dominated if any deeper route beats its score, so
        # compare it against the best score available at every deeper level.
        best_deeper = -np.inf
        for long in levels:
            if long <= short:
                continue
            deeper = by_level[long]
            n_pairs += len(short_scores) * len(deeper)
            # deeper strictly greater than each short score
            n_inverted += int(
                np.sum(len(deeper) - np.searchsorted(deeper, short_scores, side="right"))
            )
            best_deeper = max(best_deeper, float(deeper[-1]))
        dominated[short_mask] = short_scores < best_deeper

    return {
        "n_pairs": n_pairs,
        "n_inverted": n_inverted,
        "frac_inverted": n_inverted / n_pairs if n_pairs else 0.0,
        "n_dominated": int(dominated.sum()),
    }


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------
def _fmt(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format=lambda v: f"{v:.4f}")


def section_header(cfg, inputs: List[Tuple[str, str]]) -> List[str]:
    """Echo the effective configuration and the formula under audit."""
    lines = ["=" * 78, "DEPTH-INVERSION AUDIT OF THE ROUTE SCORE", "=" * 78, ""]
    lines.append(f"scorer     : {SCORER_PATH.relative_to(REPO_ROOT)}")
    lines.append(f"rdkit      : {rts._HAVE_RDKIT}")
    for path, split in inputs:
        lines.append(f"input      : {path}  -> split '{split}'")
    weights = cfg.weights
    total = sum(weights.values())
    lines.append("")
    lines.append(
        "effective weights: "
        + ", ".join(f"{k}={v / total:.3f}" for k, v in weights.items())
    )
    lines.append(
        f"lls_max = {cfg.lls_max}, neutral_balance = {cfg.neutral_balance}, "
        f"ceiling = {cfg.ceiling}, floor = {cfg.floor}"
    )
    lines.append("")
    lines.append("  y = (L + B) / 2,  L = max(0, 1 - (D - 1) / 10),  D = LLS")
    lines.append(f"  band half-gap used by 'banded': {_half_gap(cfg):.4f}")
    lines.append("")
    return lines


def section_verification(scored: pd.DataFrame) -> List[str]:
    """Per-split corner-case counts: the claims the rebuttal makes."""
    lines = ["=" * 78, "1. CORNER-CASE COUNTS PER SPLIT", "=" * 78, ""]

    drift = (scored["stored_score"] - scored["current_recomputed"]).abs()
    lines.append(
        f"stored 'synthesizability' vs re-score: max |diff| {drift.max():.2e}, "
        f"rows differing > 1e-6: {int((drift > 1e-6).sum())}"
    )
    lines.append("")

    records: List[Dict[str, Any]] = []
    for split, group in scored.groupby("split", sort=False):
        trees = group[group["has_tree"]]
        records.append(
            {
                "split": split,
                "n_routes": len(group),
                "purchasable": int((group["tier"] == "purchasable").sum()),
                "unsolved": int((group["tier"] == "unsolved").sum()),
                "partial": int((group["tier"] == "unresolved").sum()),
                "with_tree": len(trees),
                "one_step": int((trees["lls"] == 1).sum()),
                "fallback_B": int(trees["uses_fallback"].sum()),
                "one_step_fallback": int(
                    ((trees["lls"] == 1) & trees["uses_fallback"]).sum()
                ),
                "balanced_2step": int(
                    ((trees["lls"] == 2) & trees["perfectly_balanced"]).sum()
                ),
            }
        )
    table = pd.DataFrame(records)
    totals = table.drop(columns=["split"]).sum()
    totals["split"] = "ALL"
    table = pd.concat([table, pd.DataFrame([totals])[table.columns]], ignore_index=True)
    lines.append("tier and corner-case counts")
    lines.append("-" * 78)
    lines.append(table.to_string(index=False))
    lines.append("")
    lines.append(
        "  partial   = tier 'unresolved': a tree was returned but not every leaf is in stock"
    )
    lines.append(
        "  fallback_B = no step with 2+ reactants, so B = neutral_balance (unmeasured)"
    )
    lines.append(
        "  balanced_2step = LLS 2 with a measured B of exactly 1.0 (score 0.95)"
    )
    lines.append("")

    for label, mask in (
        ("one-step fallback routes (score 0.75)", scored["has_tree"]
         & (scored["lls"] == 1) & scored["uses_fallback"]),
        ("perfectly balanced two-step routes (score 0.95)", scored["has_tree"]
         & (scored["lls"] == 2) & scored["perfectly_balanced"]),
    ):
        hits = scored[mask]
        lines.append(f"{label}: {len(hits)}")
        if not hits.empty:
            columns = ["split", "lls", "n_steps", "balance", "current", "smiles"]
            shown = hits[columns].copy()
            shown["smiles"] = shown["smiles"].astype(str).str.slice(0, 58)
            lines.append(_fmt(shown))
        lines.append("")
    return lines


def section_inversions(scored: pd.DataFrame) -> List[str]:
    """Depth inversions under the shipped score, per split and pooled."""
    lines = ["=" * 78, "2. DEPTH INVERSIONS UNDER THE SHIPPED SCORE", "=" * 78, ""]
    lines.append("A pair is 'inverted' when the deeper route scores strictly higher.")
    lines.append("")

    records: List[Dict[str, Any]] = []
    trees = scored[scored["has_tree"]]
    for split, group in list(trees.groupby("split", sort=False)) + [("ALL", trees)]:
        stats = inversion_stats(
            group["lls"].to_numpy(dtype=int), group["current"].to_numpy(dtype=float)
        )
        records.append(
            {
                "split": split,
                "n_trees": len(group),
                "n_cross_pairs": stats["n_pairs"],
                "n_inverted": stats["n_inverted"],
                "frac_inverted": stats["frac_inverted"],
                "n_dominated": stats["n_dominated"],
                "frac_dominated": stats["n_dominated"] / len(group),
            }
        )
    lines.append(_fmt(pd.DataFrame(records)))
    lines.append("")
    lines.append(
        "  n_dominated = routes that some strictly deeper route outscores"
    )
    lines.append("")

    # The worst case per split: the shallowest route beaten by the deepest.
    lines.append("extreme inversions (lowest-scoring short route vs best deeper route)")
    lines.append("-" * 78)
    for split, group in trees.groupby("split", sort=False):
        for short_lls in (1, 2):
            shallow = group[group["lls"] == short_lls]
            deeper = group[group["lls"] > short_lls]
            if shallow.empty or deeper.empty:
                continue
            worst = shallow.loc[shallow["current"].idxmin()]
            best = deeper.loc[deeper["current"].idxmax()]
            lines.append(
                f"  [{split}] LLS {short_lls} at {worst['current']:.4f} "
                f"(B={worst['balance']:.4f}) < LLS {int(best['lls'])} at "
                f"{best['current']:.4f} (B={best['balance']:.4f}); "
                f"gap {best['current'] - worst['current']:+.4f}"
            )
    lines.append("")
    return lines


def section_variants(scored: pd.DataFrame, cfg) -> List[str]:
    """Cost each candidate reformulation: churn, rank agreement, inversions left."""
    lines = ["=" * 78, "3. CANDIDATE REFORMULATIONS", "=" * 78, ""]
    trees = scored[scored["has_tree"]]
    current = scored["current"].to_numpy(dtype=float)

    records: List[Dict[str, Any]] = []
    for name in VARIANTS:
        candidate = scored[name].to_numpy(dtype=float)
        delta = candidate - current
        stats = inversion_stats(
            trees["lls"].to_numpy(dtype=int), trees[name].to_numpy(dtype=float)
        )
        spearman = spearmanr(current, candidate).statistic
        kendall = kendalltau(current, candidate).statistic
        records.append(
            {
                "variant": name,
                "n_changed": int(np.sum(np.abs(delta) > 1e-6)),
                "frac_changed": float(np.mean(np.abs(delta) > 1e-6)),
                "mean_abs_delta": float(np.mean(np.abs(delta))),
                "max_abs_delta": float(np.max(np.abs(delta))),
                "mean_score": float(np.mean(candidate)),
                "spearman_vs_current": float(spearman),
                "kendall_vs_current": float(kendall),
                "frac_inverted": stats["frac_inverted"],
                "n_dominated": stats["n_dominated"],
            }
        )
    lines.append(_fmt(pd.DataFrame(records)))
    lines.append("")
    lines.append("  n_changed / frac_changed are over every route, anchors included")
    lines.append("  frac_inverted / n_dominated are over routes with a tree")
    lines.append("")

    lines.append("the two reference cases under each variant")
    lines.append("-" * 78)
    cases = [
        ("one-step, fallback B (LLS 1, B=0.5 unmeasured)", 1, cfg.neutral_balance, True),
        ("balanced two-step (LLS 2, B=1.0 measured)", 2, 1.0, False),
        ("one-step, poorly balanced (LLS 1, B=0.03)", 1, 0.03, False),
    ]
    header = f"  {'case':<48}" + "".join(f"{name:>14}" for name in VARIANTS)
    lines.append(header)
    for label, lls, balance, fallback in cases:
        values = variant_scores(lls, balance, fallback, cfg)
        lines.append(
            f"  {label:<48}" + "".join(f"{values[name]:>14.4f}" for name in VARIANTS)
        )
    lines.append("")
    return lines


def section_depth_profile(scored: pd.DataFrame) -> List[str]:
    """Score range per LLS level under each variant, to show band overlap."""
    lines = ["=" * 78, "4. SCORE RANGE PER LLS LEVEL", "=" * 78, ""]
    lines.append("Bands that overlap between consecutive LLS levels permit inversions.")
    lines.append("")
    trees = scored[scored["has_tree"]]
    for name in VARIANTS:
        grouped = (
            trees.groupby("lls")[name]
            .agg(n="size", min_score="min", max_score="max", mean_score="mean")
            .reset_index()
        )
        grouped["overlaps_next"] = False
        for position in range(len(grouped) - 1):
            grouped.loc[position, "overlaps_next"] = bool(
                grouped.loc[position + 1, "max_score"] > grouped.loc[position, "min_score"]
            )
        lines.append(f"[{name}]")
        lines.append(_fmt(grouped))
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_input_spec(spec: str) -> Tuple[str, str]:
    """Split a ``path[:label]`` input spec into its path and split label."""
    if ":" in spec:
        path, label = spec.rsplit(":", 1)
        return path, label
    return spec, Path(spec).stem


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Audit depth inversions in the route score and cost the fixes.")
    parser.add_argument(
        "--inputs", "-i", nargs="+",
        default=[
            "data/sets/routes_train_val.csv:development",
            "data/sets/routes_test.csv:held-out",
        ],
        help="routes CSVs as path[:split-label] (default: the two files under data/sets/)")
    parser.add_argument(
        "--output-dir", "-o", default="outputs/score_analysis",
        help="directory for the report and the per-route CSV")
    parser.add_argument(
        "--config", "-c", default="config/route_scoring.yaml",
        help="scoring YAML (default: config/route_scoring.yaml)")
    parser.add_argument("--sep", default=None, help="CSV delimiter (default: auto-detect)")
    return parser.parse_args()


def main() -> None:
    """Score every input route under every variant, then build the report."""
    args = parse_args()
    cfg = rts.ScoringConfig.from_yaml(args.config)
    separator: Optional[str] = (
        args.sep.encode().decode("unicode_escape") if args.sep else None
    )

    specs = [parse_input_spec(spec) for spec in args.inputs]
    frames: List[pd.DataFrame] = []
    for path, split in specs:
        frame = pd.read_csv(path, sep=separator, engine="python")
        for column in (cfg.route_col, cfg.resolved_col):
            if column not in frame.columns:
                raise SystemExit(
                    f"column '{column}' not found in {path}. Available: {list(frame.columns)}")
        print(f"scoring {path} ({len(frame)} rows) as '{split}' ...", file=sys.stderr)
        frames.append(decompose(frame, cfg, split))
    scored = pd.concat(frames, ignore_index=True)

    lines: List[str] = []
    lines += section_header(cfg, specs)
    lines += section_verification(scored)
    lines += section_inversions(scored)
    lines += section_variants(scored, cfg)
    lines += section_depth_profile(scored)
    report = "\n".join(lines)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "depth_inversion_audit_report.txt").write_text(report, encoding="utf-8")
    scored.to_csv(output_dir / "depth_inversion_audit_routes.csv", index=False)
    print(report)
    print(f"\nwrote {output_dir / 'depth_inversion_audit_report.txt'}", file=sys.stderr)
    print(f"wrote {output_dir / 'depth_inversion_audit_routes.csv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
