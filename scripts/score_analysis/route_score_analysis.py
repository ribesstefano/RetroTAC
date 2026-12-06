"""Diagnostic analysis of the route-tree synthesizability score.

Re-scores every route in one or more routes CSVs with
``retro_scores/route_scores/route_tree_score.py`` (same code, same YAML config)
and writes a text report on how the composite behaves, focusing on the fallback
fragment balance:

    score  = (w_lls * L(lls) + w_coupling * C + w_balance * B) / sum(w)
    L(lls) = 1 - (lls - 1) / (lls_max - 1)

``B`` falls back to ``neutral_balance`` when a route has no step with 2+
reactants. With the shipped config (w_lls = w_balance = 0.5, w_coupling = 0,
lls_max = 11, neutral_balance = 0.5) a one-step route with no bimolecular step
scores 0.75, while a two-step route with B = 1 scores 0.95. The report
quantifies how often that happens and what drives it:

1. per-file overview, tier counts, and a check that the stored
   ``synthesizability`` column matches a fresh re-score;
2. the analytic score grid over (lls, B) and the break-even balance a route of
   a given length needs to beat the one-step, no-coupling route;
3. empirical score by (lls, has-coupling), the fallback cases, longer routes
   that outscore them, and couplings that score below them;
4. rank inversions between LLS levels (is a shorter route scored lower than a
   longer one, and how often?);
5. small reagent-like fragments (HCl, CH2O, ...) entering the balance term;
6. sensitivity to ``neutral_balance`` and to excluding small fragments.

Outputs (in ``--output-dir``, default ``outputs/score_analysis/``):
    route_score_analysis_report.txt   the report (also printed to stdout)
    route_score_analysis_routes.csv   one row per scored route with the score
                                      decomposition, for follow-up analysis

Usage (from the repo root; needs pandas, numpy, pyyaml and RDKit for exact
heavy-atom counts -- the ``scoring`` image has all of them):

    python scripts/score_analysis/route_score_analysis.py
    python scripts/score_analysis/route_score_analysis.py \\
        --inputs data/sets/routes_test.csv data/sets/routes_train_val.csv \\
        --output-dir outputs/score_analysis --config config/route_scoring.yaml
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORER_PATH = REPO_ROOT / "retro_scores" / "route_scores" / "route_tree_score.py"


def _load_scorer():
    """Import ``route_tree_score.py`` by path.

    ``import route_scores`` would execute the package ``__init__``, which pulls
    in aizynthfinder (dropped project-wide); loading the file directly avoids
    that while still scoring with the exact production code.
    """
    spec = importlib.util.spec_from_file_location("route_tree_score", SCORER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["route_tree_score"] = module
    spec.loader.exec_module(module)
    return module


rts = _load_scorer()


@lru_cache(maxsize=None)
def hac(smiles: str) -> int:
    """Cached heavy-atom count, via the scorer's own implementation."""
    return rts.heavy_atom_count(smiles)


# ---------------------------------------------------------------------------
# Per-route decomposition
# ---------------------------------------------------------------------------
def parse_route_cell(cell: Any) -> Dict[Any, Any]:
    """Return the route dict held in a CSV cell (``{}`` if absent/malformed)."""
    if isinstance(cell, dict):
        return cell
    if not isinstance(cell, str) or not cell.strip():
        return {}
    try:
        value = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def balance_of(tree, neutral: float, min_hac: int = 0) -> float:
    """Fragment balance, optionally dropping reactants with HAC <= ``min_hac``.

    ``min_hac = 0`` reproduces the production term exactly.
    """
    step_balances: List[float] = []
    for _p, reactants, _l, _d in tree.reactions:
        counts = [hac(s) for s in reactants]
        if min_hac > 0:
            counts = [c for c in counts if c > min_hac]
        if len(counts) >= 2:
            value = rts._step_balance(counts)
            if value is not None:
                step_balances.append(value)
    return sum(step_balances) / len(step_balances) if step_balances else neutral


def composite(lls: int, coupling: float, balance: float, cfg) -> float:
    """The scorer's weighted composite, recomputed from its three terms."""
    w = cfg.weights
    total = w["lls"] * rts._length_term(lls, cfg) + w["coupling"] * coupling + w["balance"] * balance
    return total / sum(w.values())


def decompose(frame: pd.DataFrame, cfg, source: str) -> pd.DataFrame:
    """One row per input route: tier, terms, score, and small-fragment flags."""
    rows: List[Dict[str, Any]] = []
    for _i, row in frame.iterrows():
        route = parse_route_cell(row[cfg.route_col])
        resolved = bool(row[cfg.resolved_col])
        result = rts.score_route(resolved, route, cfg)
        record: Dict[str, Any] = {
            "source": source,
            "smiles": row.get(cfg.smiles_col),
            "resolved": resolved,
            "tier": result.tier,
            "note": result.note,
            "score": result.synthesizability,
            "stored_score": row.get("synthesizability", np.nan),
        }
        if result.metrics is None:
            record.update(
                n_steps=np.nan, lls=np.nan, coupling_fraction=np.nan, balance=np.nan,
                length_term=np.nan, n_coupling_steps=np.nan, n_small_frag_steps=np.nan,
                min_frag_hac=np.nan, balance_no_small=np.nan, uses_fallback=False,
            )
            rows.append(record)
            continue

        tree = rts.parse_route(route)
        metrics = result.metrics
        coupling_steps = [r for _p, r, _l, _d in tree.reactions if len(r) >= 2]
        per_step_minima = [min(hac(s) for s in reactants) for reactants in coupling_steps]
        small_steps = sum(1 for m in per_step_minima if m <= 3)
        min_frag = float(min(per_step_minima)) if per_step_minima else np.nan
        record.update(
            n_steps=metrics.n_steps,
            lls=metrics.lls,
            coupling_fraction=metrics.coupling_fraction,
            balance=metrics.fragment_balance,
            length_term=rts._length_term(metrics.lls, cfg),
            n_coupling_steps=len(coupling_steps),
            n_small_frag_steps=small_steps,
            min_frag_hac=min_frag,
            balance_no_small=balance_of(tree, cfg.neutral_balance, min_hac=3),
            uses_fallback=len(coupling_steps) == 0,
        )
        rows.append(record)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------
def _fmt(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format=lambda v: f"{v:.4f}")


def section_config(cfg, inputs: List[str]) -> List[str]:
    """Echo the effective configuration and the formula being analysed."""
    w = cfg.weights
    total = sum(w.values())
    lines = ["=" * 78, "ROUTE-TREE SCORE ANALYSIS", "=" * 78, ""]
    lines.append(f"scorer      : {SCORER_PATH.relative_to(REPO_ROOT)}")
    lines.append(f"rdkit       : {rts._HAVE_RDKIT}")
    lines.append(f"inputs      : {', '.join(inputs)}")
    lines.append("")
    lines.append("effective config")
    lines.append("-" * 78)
    for name, value in w.items():
        lines.append(f"  weight {name:<9}: {value:.3f}  (normalised {value / total:.3f})")
    lines.append(f"  lls_max          : {cfg.lls_max}")
    lines.append(f"  neutral_balance  : {cfg.neutral_balance}")
    lines.append(f"  ceiling / floor  : {cfg.ceiling} / {cfg.floor}")
    lines.append("")
    lines.append("  score  = (w_lls*L(lls) + w_coupling*C + w_balance*B) / sum(w)")
    lines.append(f"  L(lls) = 1 - (lls - 1) / ({cfg.lls_max} - 1)")
    lines.append("")
    return lines


def section_overview(scored: pd.DataFrame, cfg) -> List[str]:
    """Per-file tier counts, score summary, and stored-vs-recomputed agreement."""
    lines = ["=" * 78, "1. PER-FILE OVERVIEW", "=" * 78, ""]
    for source, group in scored.groupby("source", sort=False):
        lines.append(f"[{source}]  n = {len(group)}")
        counts = group["note"].value_counts()
        for note, count in counts.items():
            lines.append(f"    {note:<42} {count:>6}  ({100 * count / len(group):5.1f}%)")
        lines.append(f"    score: mean {group['score'].mean():.4f}  median "
                     f"{group['score'].median():.4f}  min {group['score'].min():.4f}  "
                     f"max {group['score'].max():.4f}")
        stored = pd.to_numeric(group["stored_score"], errors="coerce")
        if stored.notna().any():
            delta = (stored - group["score"]).abs()
            n_mismatch = int((delta > 1e-6).sum())
            lines.append(f"    stored 'synthesizability' column: max |diff| vs re-score "
                         f"{delta.max():.2e}, rows differing > 1e-6: {n_mismatch}")
        lines.append("")
    return lines


def section_grid(cfg) -> List[str]:
    """Analytic score surface over (lls, B) plus the break-even balance."""
    anchor = composite(1, 0.0, cfg.neutral_balance, cfg)
    lines = ["=" * 78, "2. ANALYTIC SCORE GRID AND BREAK-EVEN BALANCE", "=" * 78, ""]
    lines.append(f"reference case: lls = 1, no bimolecular step -> B = neutral_balance = "
                 f"{cfg.neutral_balance} -> score = {anchor:.4f}")
    lines.append("")
    balances = [0.0, 0.25, 0.5, 0.75, 1.0]
    header = "  lls   L(lls)" + "".join(f"   B={b:<5.2f}" for b in balances)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for lls in range(1, int(cfg.lls_max) + 1):
        cells = "".join(f"   {composite(lls, 0.0, b, cfg):<7.4f}" for b in balances)
        lines.append(f"  {lls:<5d} {rts._length_term(lls, cfg):<7.4f}{cells}")
    lines.append("")
    lines.append(f"balance B* at which a route of length lls ties the reference "
                 f"score {anchor:.4f}:")
    rows = []
    for lls in range(1, int(cfg.lls_max) + 1):
        w = cfg.weights
        if w["balance"] == 0:
            continue
        needed = (anchor * sum(w.values()) - w["lls"] * rts._length_term(lls, cfg)) / w["balance"]
        rows.append({"lls": lls, "B_needed": needed,
                     "attainable": "yes" if 0.0 <= needed <= 1.0 else "no"})
    if rows:
        lines.append(_fmt(pd.DataFrame(rows)))
    lines.append("")
    return lines


def section_empirical(scored: pd.DataFrame, cfg) -> List[str]:
    """Observed scores by LLS and coupling status, and the fallback population."""
    tree = scored[scored["lls"].notna()].copy()
    anchor = composite(1, 0.0, cfg.neutral_balance, cfg)
    lines = ["=" * 78, "3. EMPIRICAL BEHAVIOUR (routes with a tree)", "=" * 78, ""]
    lines.append(f"routes with a tree: {len(tree)}")
    n_fb = int(tree["uses_fallback"].sum())
    lines.append(f"routes with no bimolecular step (B = fallback {cfg.neutral_balance}): "
                 f"{n_fb}  ({100 * n_fb / max(len(tree), 1):.2f}%)")
    lines.append("")

    lines.append("score by LLS and coupling status")
    lines.append("-" * 78)
    grouped = tree.groupby(["lls", "uses_fallback"]).agg(
        n=("score", "size"), mean_score=("score", "mean"),
        min_score=("score", "min"), max_score=("score", "max"),
        mean_balance=("balance", "mean"),
    ).reset_index()
    lines.append(_fmt(grouped))
    lines.append("")

    exact = tree[np.isclose(tree["score"], anchor, atol=1e-9)]
    lines.append(f"routes scoring exactly the reference {anchor:.4f}: {len(exact)}")
    if len(exact):
        lines.append(_fmt(exact.groupby(["lls", "uses_fallback"]).size()
                          .reset_index(name="n")))
    lines.append("")

    one_fb = tree[(tree["lls"] == 1) & tree["uses_fallback"]]
    longer_better = tree[(tree["lls"] > 1) & (tree["score"] > anchor)]
    lines.append(f"one-step routes with no bimolecular step : {len(one_fb)} "
                 f"(all score {anchor:.4f})")
    lines.append(f"routes with lls > 1 scoring above {anchor:.4f}: {len(longer_better)} "
                 f"({100 * len(longer_better) / max(len(tree), 1):.2f}% of trees)")
    if len(longer_better):
        lines.append(_fmt(longer_better.groupby("lls").agg(
            n=("score", "size"), mean_score=("score", "mean"),
            max_score=("score", "max"), mean_balance=("balance", "mean")).reset_index()))
    lines.append("")

    coupled_below = tree[(~tree["uses_fallback"]) & (tree["score"] < anchor)]
    lines.append(f"routes WITH real couplings scoring below the no-coupling reference "
                 f"{anchor:.4f}: {len(coupled_below)} "
                 f"({100 * len(coupled_below) / max(len(tree), 1):.2f}% of trees)")
    short_coupled_below = coupled_below[coupled_below["lls"] <= 2]
    lines.append(f"  of which lls <= 2 (genuinely short, measurably balanced, yet ranked "
                 f"below an unmeasured route): {len(short_coupled_below)}")
    if len(short_coupled_below):
        lines.append(_fmt(short_coupled_below[["source", "lls", "balance", "score"]]
                          .sort_values("score").head(10)))
    lines.append("")
    return lines


def section_inversions(scored: pd.DataFrame, cfg) -> List[str]:
    """How often a shorter route is scored below a longer one."""
    tree = scored[scored["lls"].notna()]
    lines = ["=" * 78, "4. RANK INVERSIONS ACROSS LLS LEVELS", "=" * 78, ""]
    lines.append("For each (short lls i < long lls j): share of cross pairs where the")
    lines.append("longer route scores strictly higher than the shorter one.")
    lines.append("")
    by_lls = {int(k): v["score"].to_numpy() for k, v in tree.groupby("lls")}
    rows = []
    for i in sorted(by_lls):
        for j in sorted(by_lls):
            if j <= i:
                continue
            short, long = by_lls[i], by_lls[j]
            if len(short) == 0 or len(long) == 0:
                continue
            # Inverted = the longer route scores strictly higher, i.e. for each
            # long score, the number of short scores strictly below it.
            order = np.sort(short)
            inverted = int(np.sum(np.searchsorted(order, long, side="left")))
            rows.append({"lls_short": i, "lls_long": j, "n_pairs": len(short) * len(long),
                         "frac_inverted": inverted / (len(short) * len(long))})
    table = pd.DataFrame(rows)
    if len(table):
        lines.append(_fmt(table))
        overall = (table["frac_inverted"] * table["n_pairs"]).sum() / table["n_pairs"].sum()
        lines.append("")
        lines.append(f"overall inverted share over all cross-length pairs: {overall:.4f}")
    lines.append("")
    return lines


def section_small_fragments(scored: pd.DataFrame) -> List[str]:
    """Reagent-sized fragments entering the balance term."""
    tree = scored[scored["lls"].notna()]
    coupled = tree[~tree["uses_fallback"]]
    lines = ["=" * 78, "5. SMALL FRAGMENTS IN THE BALANCE TERM", "=" * 78, ""]
    if not len(coupled):
        lines.append("no routes with bimolecular steps.")
        return lines + [""]
    with_small = coupled[coupled["n_small_frag_steps"] > 0]
    lines.append(f"routes with >= 1 bimolecular step: {len(coupled)}")
    lines.append(f"  with >= 1 step whose smallest reactant has HAC <= 3 "
                 f"(HCl, H2O, CH2O, ...): {len(with_small)} "
                 f"({100 * len(with_small) / len(coupled):.2f}%)")
    lines.append("")
    lines.append("smallest fragment HAC across a route's coupling steps:")
    lines.append(_fmt(coupled["min_frag_hac"].value_counts().sort_index()
                      .head(12).reset_index(name="n")))
    lines.append("")
    delta = coupled["balance_no_small"] - coupled["balance"]
    lines.append("effect of dropping HAC <= 3 reactants from the balance term:")
    lines.append(f"  mean B with small fragments   : {coupled['balance'].mean():.4f}")
    lines.append(f"  mean B without them           : {coupled['balance_no_small'].mean():.4f}")
    lines.append(f"  mean change                   : {delta.mean():+.4f} "
                 f"(max {delta.max():+.4f}, min {delta.min():+.4f})")
    lines.append("")
    return lines


def section_sensitivity(scored: pd.DataFrame, cfg) -> List[str]:
    """Sensitivity of the fallback population to neutral_balance."""
    tree = scored[scored["lls"].notna()].copy()
    lines = ["=" * 78, "6. SENSITIVITY TO neutral_balance", "=" * 78, ""]
    lines.append("Re-scoring only the fallback routes under other neutral_balance values,")
    lines.append("holding every other term fixed. 'frac_longer_above_1step' is the share of")
    lines.append("lls > 1 routes scoring above the one-step no-coupling route.")
    lines.append("")
    rows = []
    fallback_mask = tree["uses_fallback"].to_numpy()
    for neutral in [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]:
        balances = np.where(fallback_mask, neutral, tree["balance"].to_numpy())
        w = cfg.weights
        scores = (w["lls"] * tree["length_term"].to_numpy()
                  + w["coupling"] * tree["coupling_fraction"].to_numpy()
                  + w["balance"] * balances) / sum(w.values())
        anchor = composite(1, 0.0, neutral, cfg)
        longer = tree["lls"].to_numpy() > 1
        rows.append({
            "neutral_balance": neutral,
            "1step_nocoupling_score": anchor,
            "mean_score": scores.mean(),
            "mean_score_fallback": scores[fallback_mask].mean() if fallback_mask.any() else np.nan,
            "frac_longer_above_1step": float(np.mean(scores[longer] > anchor)) if longer.any() else np.nan,
        })
    lines.append(_fmt(pd.DataFrame(rows)))
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Diagnostic analysis of the route-tree synthesizability score.")
    parser.add_argument(
        "--inputs", "-i", nargs="+",
        default=["data/sets/routes_test.csv", "data/sets/routes_train_val.csv"],
        help="routes CSVs to analyse (default: the two files under data/sets/)")
    parser.add_argument(
        "--output-dir", "-o", default="outputs/score_analysis",
        help="directory for the report and the per-route CSV")
    parser.add_argument(
        "--config", "-c", default="config/route_scoring.yaml",
        help="scoring YAML (default: config/route_scoring.yaml)")
    parser.add_argument("--sep", default=None,
                        help="CSV delimiter (default: auto-detect)")
    return parser.parse_args()


def main() -> None:
    """Score every input route, build the report, and write both outputs."""
    args = parse_args()
    cfg = rts.ScoringConfig.from_yaml(args.config)

    separator: Optional[str] = args.sep.encode().decode("unicode_escape") if args.sep else None
    frames: List[pd.DataFrame] = []
    for path in args.inputs:
        frame = pd.read_csv(path, sep=separator, engine="python")
        for column in (cfg.route_col, cfg.resolved_col):
            if column not in frame.columns:
                raise SystemExit(
                    f"column '{column}' not found in {path}. Available: {list(frame.columns)}")
        print(f"scoring {path} ({len(frame)} rows) ...", file=sys.stderr)
        frames.append(decompose(frame, cfg, Path(path).name))
    scored = pd.concat(frames, ignore_index=True)

    lines: List[str] = []
    lines += section_config(cfg, args.inputs)
    lines += section_overview(scored, cfg)
    lines += section_grid(cfg)
    lines += section_empirical(scored, cfg)
    lines += section_inversions(scored, cfg)
    lines += section_small_fragments(scored)
    lines += section_sensitivity(scored, cfg)
    report = "\n".join(lines)
    print(report)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "route_score_analysis_report.txt"
    report_path.write_text(report + "\n", encoding="utf-8")
    csv_path = output_dir / "route_score_analysis_routes.csv"
    scored.to_csv(csv_path, index=False)
    print(f"\nreport saved -> {report_path}\nper-route CSV saved -> {csv_path}")


if __name__ == "__main__":
    main()
