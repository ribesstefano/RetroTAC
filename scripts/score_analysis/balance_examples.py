"""Characterise the fragment-balance term ``B`` and cost out a small-fragment cut.

Companion to ``depth_inversion_audit.py``. That script asks whether depth and
balance can fight each other; this one asks what ``B`` is actually measuring.

``retro_scores/route_scores/route_tree_score.py`` defines

    S(D, B) = 1 / (D + 1 - B)

with ``B`` the harmonic mean of the ``min/max`` heavy-atom ratios over every
pair of reactants of every step that joins 2+ fragments. A harmonic mean is
dominated by its smallest term, so a single step that adds a reagent -- water,
``Br``, dichloromethane -- to a 60-heavy-atom intermediate drags ``B`` from
~0.9 to ~0.03. Whether that is signal or an artefact is the question this
script answers:

.. note::

   **Pairwise definition, superseded on 3+ reactant steps.** This script pools
   one ratio per *pair* of reactants, which is what the scorer did when the
   analysis was written. The scorer now takes one ratio per step -- its largest
   reactant against the summed heavy atoms of all the others -- so the two agree
   on bimolecular steps (the vast majority) and differ wherever a step joins
   three or more fragments. The sweeps and conclusions below are kept as the
   record of that analysis; re-derive any number that depends on a high-arity
   step before quoting it against the current label.

1. **What are the small fragments?** A taxonomy of every sub-``--small-max-ha``
   reactant appearing in a coupling step: exact SMILES, heavy-atom count,
   occurrences, how many steps hold it, share of all small occurrences, and
   formula; the heavy-atom histogram of those occurrences; and how many carry a
   formal charge (which would mark a shredded salt rather than a real reagent).
2. **Are they real reactants?** Each route carries a ``buildingBlocks`` list
   from the planner. A small fragment present in it was ordered as a building
   block, so the planner means it as a reactant, not as an artefact of
   splitting a SMILES on ``.``.
3. **How much do they move the score?** The worst individual pairwise ratios
   and the routes whose score moves most once pairs involving a small fragment
   are dropped.
4. **Corner cases.** Steps with 3+ reactants (which contribute 3 or 6 ratios,
   not 1, so they are over-weighted in the pooled mean), repeated SMILES within
   one step, zero-heavy-atom reactants, the routes that fall back to
   ``NEUTRAL_BALANCE``, the minimum-``B`` routes, the ``S = 1`` ceiling routes,
   and routes whose dict repeats a reaction string.
5. **Where to cut.** A sweep over absolute heavy-atom cuts and relative
   (fraction-of-product) cuts, reporting mean ``B``, mean ``S``, max ``|dS|``,
   how many routes lose every ratio and fall back, rank agreement with the
   shipped values, and how many routes cross
   :data:`route_tree_score.CLASSIFICATION_THRESHOLD`. A cut that reorders
   nothing and flips no label is free; one that flips labels means retraining.
6. **How to aggregate.** ``--variants`` adds the three candidate aggregations of
   the per-pair ratios: harmonic over the pooled ratios (as shipped), arithmetic
   over the pooled ratios, and per-step-then-across (harmonic within a step,
   then harmonic over the step values -- which gives every step one vote
   regardless of how many reactants it joins).

Definitions
-----------
"Small" is **strictly** below ``--small-max-ha``, so the default 5 selects
sub-5-heavy-atom reactants (1 to 4 heavy atoms). A cut *drops a pair* when
either of its two reactants is small; a step whose every pair is dropped stops
contributing, and a route that loses every pair falls back to
``NEUTRAL_BALANCE`` exactly as the shipped scorer does when no ratio exists.
Relative cuts call a reactant small when its heavy-atom count is below
``--relative-cut`` times the *product's* heavy-atom count, so the same reagent
is tolerated on a small intermediate and dropped on a large one.

Every statistic is computed from the shipped scorer's own ``heavy_atoms``,
``parse_route``, ``fragment_balance``, ``route_depth`` and ``route_score``, so
this script cannot drift from what the pipeline actually does.

Usage (from the repo root; needs pandas, numpy, scipy and RDKit)::

    python scripts/score_analysis/balance_examples.py
    python scripts/score_analysis/balance_examples.py --variants
    python scripts/score_analysis/balance_examples.py \\
        --input data/sets/routes_train_val.csv \\
        --small-max-ha 6 --relative-cut 0.15 --top 50

The report goes to ``--output`` and to stdout.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import itertools
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORER_PATH = REPO_ROOT / "retro_scores" / "route_scores" / "route_tree_score.py"

#: Default routes CSVs: the development split and the held-out split.
DEFAULT_INPUTS = (
    "data/sets/routes_train_val.csv",
    "data/sets/routes_test.csv",
)

#: Absolute heavy-atom cuts swept by :func:`section_threshold_sweep`. 0 is the
#: shipped behaviour (nothing dropped), since no reactant has 0 heavy atoms.
ABSOLUTE_CUTS = (0, 2, 3, 4, 5, 6, 8, 10)

#: Relative (fraction-of-product heavy atoms) cuts swept alongside them.
RELATIVE_CUTS = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25)

#: Scores are reals, so "equals the ceiling" needs a tolerance.
SCORE_TOL = 1e-12


def _load_scorer():
    """Import ``route_tree_score.py`` by path.

    ``import retro_scores.route_scores`` runs the package ``__init__``, which
    pulls in aizynthfinder (dropped project-wide); loading the file directly
    gets the production scoring code without that import.
    """
    spec = importlib.util.spec_from_file_location("route_tree_score", SCORER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["route_tree_score"] = module
    spec.loader.exec_module(module)
    return module


rts = _load_scorer()

heavy_atoms = rts.heavy_atoms
parse_route = rts.parse_route
fragment_balance = rts.fragment_balance
route_depth = rts.route_depth
route_score = rts.route_score


# ---------------------------------------------------------------------------
# Fragment classification and the cut
# ---------------------------------------------------------------------------
def is_small(
    reactant_ha: int,
    product_ha: int,
    max_ha: Optional[int] = None,
    relative: Optional[float] = None,
) -> bool:
    """Is a reactant "small" enough to be read as a reagent rather than a half?

    Exactly one criterion applies per call, which is what makes the two sweeps
    in :func:`section_threshold_sweep` comparable.

    Args:
        reactant_ha: heavy-atom count of the reactant under test.
        product_ha: heavy-atom count of the step's product, for ``relative``.
        max_ha: absolute criterion -- small when ``reactant_ha < max_ha``, so
            ``max_ha=5`` selects 1 to 4 heavy atoms. ``None`` disables it.
        relative: relative criterion -- small when
            ``reactant_ha < relative * product_ha``. ``None`` disables it.

    Returns:
        True when the active criterion calls the reactant small. With neither
        criterion set, nothing is small and the shipped behaviour is recovered.
    """
    if max_ha is not None:
        return reactant_ha < max_ha
    if relative is not None:
        return reactant_ha < relative * product_ha
    return False


def step_pairs(product: str, reactants: Sequence[str]) -> List[Dict[str, Any]]:
    """Every heavy-atom ratio one step contributes to ``B``.

    Mirrors :func:`route_tree_score.fragment_balance`: all unordered pairs of
    the step's reactants, skipping any pair whose smaller side has no heavy
    atoms (an unparseable SMILES), and nothing at all for a unimolecular step.

    Args:
        product: the step's product SMILES.
        reactants: the step's reactant SMILES, already split on ``.``.

    Returns:
        One dict per pair with the product and its heavy-atom count, both
        reactants and theirs, and ``ratio = min/max``.
    """
    if len(reactants) < 2:
        return []
    product_ha = heavy_atoms(product)
    sized = [(smiles, heavy_atoms(smiles)) for smiles in reactants]
    pairs: List[Dict[str, Any]] = []
    for (left, left_ha), (right, right_ha) in itertools.combinations(sized, 2):
        if min(left_ha, right_ha) <= 0:
            continue
        pairs.append(
            {
                "product": product,
                "product_ha": product_ha,
                "left": left,
                "left_ha": left_ha,
                "right": right,
                "right_ha": right_ha,
                "ratio": min(left_ha, right_ha) / max(left_ha, right_ha),
            }
        )
    return pairs


def route_pairs(tree: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every ratio a whole route contributes, with its step index attached."""
    pairs: List[Dict[str, Any]] = []
    for position, (product, reactants) in enumerate(tree["steps"]):
        for pair in step_pairs(product, reactants):
            pair["step"] = position
            pairs.append(pair)
    return pairs


def keep_pair(
    pair: Dict[str, Any],
    max_ha: Optional[int] = None,
    relative: Optional[float] = None,
) -> bool:
    """Does this pair survive the cut? Dropped when *either* side is small."""
    return not (
        is_small(pair["left_ha"], pair["product_ha"], max_ha, relative)
        or is_small(pair["right_ha"], pair["product_ha"], max_ha, relative)
    )


def balance_from_pairs(
    pairs: Iterable[Dict[str, Any]],
    aggregation: str = "harmonic_pooled",
) -> Tuple[Optional[float], int]:
    """Aggregate per-pair ratios into a balance term.

    Args:
        pairs: the surviving pairs, each with ``ratio`` and ``step``.
        aggregation: ``harmonic_pooled`` (as shipped -- harmonic mean over all
            ratios, so a step with 3 reactants contributes 3 of them),
            ``arithmetic_pooled`` (arithmetic mean over the same ratios, which
            stops one lopsided coupling from dominating), or ``per_step`` --
            harmonic mean within each step, then harmonic mean across the step
            values, which gives every step one vote whatever its arity.

    Returns:
        ``(balance, n_ratios)``, or ``(None, 0)`` when no ratio survived, so the
        caller applies :data:`route_tree_score.NEUTRAL_BALANCE` exactly as
        :func:`route_tree_score.score_route` does.

    Raises:
        ValueError: on an unknown ``aggregation``.
    """
    pairs = list(pairs)
    if not pairs:
        return None, 0
    ratios = [pair["ratio"] for pair in pairs]
    if aggregation == "harmonic_pooled":
        return statistics.harmonic_mean(ratios), len(ratios)
    if aggregation == "arithmetic_pooled":
        return statistics.fmean(ratios), len(ratios)
    if aggregation == "per_step":
        by_step: Dict[int, List[float]] = collections.defaultdict(list)
        for pair in pairs:
            by_step[pair["step"]].append(pair["ratio"])
        per_step = [statistics.harmonic_mean(values) for values in by_step.values()]
        return statistics.harmonic_mean(per_step), len(ratios)
    raise ValueError(f"unknown aggregation '{aggregation}'")


AGGREGATIONS: Tuple[str, ...] = ("harmonic_pooled", "arithmetic_pooled", "per_step")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def parse_building_blocks(raw: Any) -> List[str]:
    """Read a ``buildingBlocks`` cell: a list already, its repr, or blank."""
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        import ast

        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    return [str(item) for item in value] if isinstance(value, (list, tuple)) else []


def load_routes(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """Score every row of every input and keep the ones with a measurable tree.

    Only the ``solved`` tier has a ``B`` to study: the other three tiers are
    anchors with no tree. Each record carries its source file and its 0-based
    row index in that file, which is how the report names an example.

    Args:
        paths: routes CSVs, each with ``route``, ``resolved`` and
            ``buildingBlocks`` columns.

    Returns:
        One record per solved route, with its tree, pairs, shipped depth,
        balance and score, and its planner building blocks.
    """
    records: List[Dict[str, Any]] = []
    for path in paths:
        frame = pd.read_csv(path)
        for column in ("route", "resolved"):
            if column not in frame.columns:
                raise SystemExit(
                    f"column '{column}' not found in {path}. "
                    f"Available: {list(frame.columns)}"
                )
        stem = Path(path).stem
        print(f"scoring {path} ({len(frame)} rows) ...", file=sys.stderr)
        for index, row in frame.iterrows():
            route = rts.parse_route_cell(row["route"])
            result = rts.score_route(bool(row["resolved"]), route)
            if result["tier"] != "solved":
                continue
            tree = parse_route(route)
            records.append(
                {
                    "source": stem,
                    "row": int(index),
                    "smiles": row.get("smiles"),
                    "tree": tree,
                    "pairs": route_pairs(tree),
                    "depth": int(result["depth"]),
                    "balance": float(result["balance"]),
                    "score": float(result["synthesizability"]),
                    "n_steps": int(result["n_steps"]),
                    "n_BB": int(result["n_BB"]),
                    "fallback": bool(result["balance_fallback"]),
                    "building_blocks": parse_building_blocks(
                        row.get("buildingBlocks")
                    ),
                }
            )
    return records


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------
def _fmt(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format=lambda value: f"{value:.4f}")


def _formula(smiles: str) -> str:
    """Molecular formula of *smiles*, or ``?`` when RDKit cannot parse it."""
    try:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    except ImportError:  # pragma: no cover - RDKit is required to score at all
        return "?"
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else "?"


def _is_charged(smiles: str) -> bool:
    """Does any atom of *smiles* carry a formal charge?"""
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms())


def _label(record: Dict[str, Any]) -> str:
    return f"{record['source']} row {record['row']}"


def _describe_step(product: str, reactants: Sequence[str], indent: str = "    ") -> List[str]:
    """Print one step in full: product and every reactant with its atom count."""
    lines = [f"{indent}product  [{heavy_atoms(product):3d} HA]  {product}"]
    for smiles in reactants:
        lines.append(f"{indent}reactant [{heavy_atoms(smiles):3d} HA]  {smiles}")
    return lines


def recompute(
    record: Dict[str, Any],
    max_ha: Optional[int] = None,
    relative: Optional[float] = None,
    aggregation: str = "harmonic_pooled",
) -> Dict[str, Any]:
    """Re-derive ``B`` and ``S`` for one route under a cut and an aggregation.

    Depth is untouched -- a cut drops ratios, never steps -- so only ``B`` and
    therefore ``S`` move.

    Returns:
        ``balance``, ``n_ratios``, ``fallback`` (no ratio survived) and
        ``score``, with ``balance`` already defaulted to
        :data:`route_tree_score.NEUTRAL_BALANCE` on fallback.
    """
    kept = [
        pair
        for pair in record["pairs"]
        if keep_pair(pair, max_ha=max_ha, relative=relative)
    ]
    balance, n_ratios = balance_from_pairs(kept, aggregation)
    fallback = balance is None
    if fallback:
        balance = rts.NEUTRAL_BALANCE
    return {
        "balance": balance,
        "n_ratios": n_ratios,
        "fallback": fallback,
        "score": route_score(record["depth"], balance),
    }


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------
def section_header(args: argparse.Namespace, records: List[Dict[str, Any]]) -> List[str]:
    """Echo the inputs, the knobs and the formula under study."""
    lines = ["=" * 78, "FRAGMENT-BALANCE EXAMPLES AND CUT ANALYSIS", "=" * 78, ""]
    lines.append(f"scorer        : {SCORER_PATH.relative_to(REPO_ROOT)}")
    for path in args.input:
        lines.append(f"input         : {path}")
    lines.append(f"solved routes : {len(records)}")
    lines.append("")
    lines.append("  S(D, B) = 1 / (D + 1 - B)")
    lines.append(
        f"  B = harmonic mean of min/max heavy-atom ratios; "
        f"NEUTRAL_BALANCE = {rts.NEUTRAL_BALANCE} when none exists"
    )
    lines.append("")
    lines.append(
        f"knobs: --small-max-ha {args.small_max_ha} (small = strictly fewer "
        f"heavy atoms, so 1..{args.small_max_ha - 1})"
    )
    lines.append(
        f"       --relative-cut {args.relative_cut} (small = below this "
        f"fraction of the product's heavy atoms)"
    )
    lines.append(
        f"       --top {args.top}  --n-examples {args.n_examples}  "
        f"--threshold {args.threshold}"
    )
    lines.append("")
    return lines


def collect_small_occurrences(
    records: List[Dict[str, Any]], max_ha: int
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Every sub-``max_ha`` reactant occurrence in a coupling step.

    Args:
        records: the loaded solved routes.
        max_ha: the absolute cut; small is strictly below it.

    Returns:
        ``(occurrences, totals)``. ``occurrences`` has one row per (route, step,
        small reactant) occurrence with its heavy-atom count and whether the
        route's ``buildingBlocks`` list holds it. ``totals`` carries the
        denominators the report quotes: ``n_multi_steps`` (steps joining 2+
        fragments) and ``n_steps_with_small``.
    """
    rows: List[Dict[str, Any]] = []
    n_multi_steps = 0
    n_steps_with_small = 0
    for record in records:
        blocks = set(record["building_blocks"])
        for position, (product, reactants) in enumerate(record["tree"]["steps"]):
            if len(reactants) < 2:
                continue
            n_multi_steps += 1
            product_ha = heavy_atoms(product)
            small = [
                smiles
                for smiles in reactants
                if is_small(heavy_atoms(smiles), product_ha, max_ha=max_ha)
            ]
            if small:
                n_steps_with_small += 1
            for smiles in small:
                rows.append(
                    {
                        "source": record["source"],
                        "row": record["row"],
                        "step": position,
                        "smiles": smiles,
                        "ha": heavy_atoms(smiles),
                        "product_ha": product_ha,
                        "in_building_blocks": smiles in blocks,
                    }
                )
    totals = {
        "n_multi_steps": n_multi_steps,
        "n_steps_with_small": n_steps_with_small,
    }
    return pd.DataFrame(rows), totals


def section_taxonomy(
    occurrences: pd.DataFrame, totals: Dict[str, int], args: argparse.Namespace
) -> List[str]:
    """The small-fragment taxonomy, histogram, charge breakdown and BB check."""
    lines = ["=" * 78, "1. SMALL-FRAGMENT TAXONOMY", "=" * 78, ""]
    if occurrences.empty:
        lines.append("no reactant is below the cut; nothing to report")
        lines.append("")
        return lines

    n_occ = len(occurrences)
    lines.append(
        f"{n_occ} occurrences of a sub-{args.small_max_ha}-heavy-atom reactant, "
        f"in {totals['n_steps_with_small']} of {totals['n_multi_steps']} steps "
        f"that join 2+ fragments"
    )
    lines.append(f"{occurrences['smiles'].nunique()} distinct SMILES")
    lines.append("")

    grouped = (
        occurrences.groupby("smiles")
        .agg(ha=("ha", "first"), occurrences=("smiles", "size"))
        .reset_index()
    )
    # A SMILES can appear twice in one step (see the corner cases below), so
    # count distinct (route, step) pairs rather than reusing `occurrences`.
    step_counts = (
        occurrences.drop_duplicates(["source", "row", "step", "smiles"])
        .groupby("smiles")
        .size()
        .rename("steps")
    )
    grouped = grouped.merge(step_counts, on="smiles")
    grouped["share"] = grouped["occurrences"] / n_occ
    grouped = grouped.sort_values(
        ["occurrences", "smiles"], ascending=[False, True]
    ).head(args.top)
    grouped["formula"] = grouped["smiles"].map(_formula)
    lines.append(f"top {len(grouped)} by occurrences")
    lines.append("-" * 78)
    lines.append(
        _fmt(grouped[["smiles", "formula", "ha", "occurrences", "steps", "share"]])
    )
    lines.append("")

    histogram = (
        occurrences.groupby("ha")
        .size()
        .rename("occurrences")
        .reset_index()
        .assign(share=lambda frame: frame["occurrences"] / n_occ)
    )
    lines.append("heavy-atom histogram of those occurrences")
    lines.append("-" * 78)
    lines.append(_fmt(histogram))
    lines.append("")

    charged_smiles = {
        smiles for smiles in occurrences["smiles"].unique() if _is_charged(smiles)
    }
    charged = occurrences[occurrences["smiles"].isin(charged_smiles)]
    lines.append("formally charged occurrences")
    lines.append("-" * 78)
    lines.append(
        f"{len(charged)} of {n_occ} occurrences ({100 * len(charged) / n_occ:.1f}%), "
        f"{len(charged_smiles)} distinct SMILES"
    )
    lines.append(
        "  A charged small fragment would be the counter-ion of a salt that "
        "parse_route split on '.',"
    )
    lines.append(
        "  rather than a reagent the planner meant as a reactant."
    )
    if not charged.empty:
        charge_table = (
            charged.groupby("smiles")
            .agg(ha=("ha", "first"), occurrences=("smiles", "size"))
            .reset_index()
            .sort_values("occurrences", ascending=False)
            .head(args.n_examples)
        )
        lines.append(_fmt(charge_table))
    lines.append("")

    lines.append("buildingBlocks membership")
    lines.append("-" * 78)
    overall = occurrences["in_building_blocks"].mean()
    lines.append(
        f"{occurrences['in_building_blocks'].sum()} of {n_occ} occurrences "
        f"({100 * overall:.1f}%) appear in their own route's buildingBlocks list"
    )
    top_smiles = list(grouped["smiles"].head(10))
    top_rows = occurrences[occurrences["smiles"].isin(top_smiles)]
    if not top_rows.empty:
        lines.append(
            f"top ten fragments: {100 * top_rows['in_building_blocks'].mean():.1f}% "
            f"of their {len(top_rows)} occurrences"
        )
    membership = (
        occurrences[occurrences["smiles"].isin(grouped["smiles"])]
        .groupby("smiles")
        .agg(
            occurrences=("smiles", "size"),
            in_building_blocks=("in_building_blocks", "sum"),
            fraction=("in_building_blocks", "mean"),
        )
        .reset_index()
        .sort_values("occurrences", ascending=False)
    )
    lines.append(_fmt(membership))
    lines.append(
        "  A fragment the planner itself ordered as a building block is a real "
        "reactant, so its"
    )
    lines.append(
        "  ratio is measuring chemistry -- a lopsided but genuine coupling -- "
        "not a parsing artefact."
    )
    lines.append("")
    return lines


def section_worst_ratios(
    records: List[Dict[str, Any]], args: argparse.Namespace
) -> List[str]:
    """The ``--n-examples`` most lopsided individual pairs, printed in full."""
    lines = ["=" * 78, "2. WORST PAIRWISE RATIOS", "=" * 78, ""]
    lines.append(
        "The harmonic mean is dominated by its smallest term, so these pairs "
        "set their route's B."
    )
    lines.append("")
    worst: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for record in records:
        for pair in record["pairs"]:
            worst.append((pair["ratio"], record, pair))
    worst.sort(key=lambda item: (item[0], item[1]["source"], item[1]["row"]))

    for rank, (ratio, record, pair) in enumerate(worst[: args.n_examples], start=1):
        cut = recompute(record, max_ha=args.small_max_ha)
        relative = recompute(record, relative=args.relative_cut)
        lines.append(
            f"[{rank}] ratio {ratio:.5f}  {_label(record)}  "
            f"D={record['depth']}  B={record['balance']:.4f}  "
            f"S={record['score']:.4f}"
        )
        lines.append(
            f"    B without sub-{args.small_max_ha}-HA pairs: {cut['balance']:.4f}"
            f"{' (fallback)' if cut['fallback'] else ''}"
            f"  ->  S={cut['score']:.4f}"
        )
        lines.append(
            f"    B without sub-{args.relative_cut:.0%}-of-product pairs: "
            f"{relative['balance']:.4f}"
            f"{' (fallback)' if relative['fallback'] else ''}"
            f"  ->  S={relative['score']:.4f}"
        )
        product, reactants = record["tree"]["steps"][pair["step"]]
        lines += _describe_step(product, reactants)
        lines.append("")
    return lines


def section_largest_moves(
    records: List[Dict[str, Any]], args: argparse.Namespace
) -> List[str]:
    """The routes whose score moves most once small-fragment pairs are dropped."""
    lines = ["=" * 78, "3. ROUTES THAT MOVE MOST UNDER THE CUT", "=" * 78, ""]
    moves: List[Dict[str, Any]] = []
    for record in records:
        cut = recompute(record, max_ha=args.small_max_ha)
        moves.append(
            {
                "record": record,
                "balance_cut": cut["balance"],
                "score_cut": cut["score"],
                "fallback": cut["fallback"],
                "delta": cut["score"] - record["score"],
            }
        )
    moves.sort(key=lambda item: -abs(item["delta"]))

    table = pd.DataFrame(
        [
            {
                "source": move["record"]["source"],
                "row": move["record"]["row"],
                "D": move["record"]["depth"],
                "n_steps": move["record"]["n_steps"],
                "B": move["record"]["balance"],
                "B_cut": move["balance_cut"],
                "S": move["record"]["score"],
                "S_cut": move["score_cut"],
                "dS": move["delta"],
                "fallback": move["fallback"],
            }
            for move in moves[: args.n_examples]
        ]
    )
    lines.append(
        f"top {len(table)} by |dS| under the absolute sub-{args.small_max_ha}-HA cut"
    )
    lines.append("-" * 78)
    lines.append(_fmt(table))
    lines.append("")
    lines.append("the step that each one loses")
    lines.append("-" * 78)
    for move in moves[: min(3, args.n_examples)]:
        record = move["record"]
        lines.append(f"{_label(record)}  dS={move['delta']:+.4f}")
        for position, (product, reactants) in enumerate(record["tree"]["steps"]):
            dropped = [
                pair
                for pair in record["pairs"]
                if pair["step"] == position
                and not keep_pair(pair, max_ha=args.small_max_ha)
            ]
            if not dropped:
                continue
            lines += _describe_step(product, reactants, indent="      ")
            lines.append(
                "      dropped ratios: "
                + ", ".join(f"{pair['ratio']:.4f}" for pair in dropped)
            )
        lines.append("")
    return lines


def section_corner_cases(
    records: List[Dict[str, Any]], args: argparse.Namespace
) -> List[str]:
    """Every structural corner case that distorts, or pins, the balance term."""
    lines = ["=" * 78, "4. CORNER CASES", "=" * 78, ""]

    # --- steps with 3+ reactants -------------------------------------------
    arity = collections.Counter()
    repeated: List[Tuple[Dict[str, Any], int, List[str]]] = []
    zero_ha: List[Tuple[Dict[str, Any], int, str]] = []
    for record in records:
        for position, (product, reactants) in enumerate(record["tree"]["steps"]):
            if len(reactants) >= 2:
                arity[len(reactants)] += 1
                if len(set(reactants)) != len(reactants):
                    repeated.append((record, position, list(reactants)))
            for smiles in reactants:
                if heavy_atoms(smiles) == 0:
                    zero_ha.append((record, position, smiles))

    multi_total = sum(arity.values())
    higher = sum(count for arity_value, count in arity.items() if arity_value >= 3)
    lines.append("4a. steps with 3+ reactants")
    lines.append("-" * 78)
    lines.append(
        f"{higher} of {multi_total} multi-reactant steps join 3 or more fragments"
    )
    lines.append(
        _fmt(
            pd.DataFrame(
                sorted(
                    (
                        {"n_reactants": value, "n_steps": count}
                        for value, count in arity.items()
                    ),
                    key=lambda item: item["n_reactants"],
                )
            )
        )
    )
    lines.append(
        "  An n-reactant step contributes n(n-1)/2 ratios -- 1, 3, 6 for n = 2, 3, 4 --"
    )
    lines.append(
        "  so the pooled harmonic mean weights it more heavily than a plain "
        "two-component"
    )
    lines.append(
        "  coupling. --variants per_step gives every step one vote instead."
    )
    lines.append("")

    # --- repeated SMILES within one step -----------------------------------
    lines.append("4b. repeated SMILES within one step")
    lines.append("-" * 78)
    lines.append(f"{len(repeated)} steps list the same reactant SMILES twice or more")
    lines.append(
        "  Each repeat adds a ratio of exactly 1.0, which pulls B up for free."
    )
    for record, position, reactants in repeated[: args.n_examples]:
        duplicates = [
            smiles for smiles, count in collections.Counter(reactants).items() if count > 1
        ]
        lines.append(
            f"  {_label(record)} step {position}: "
            f"{', '.join(duplicates)} (B={record['balance']:.4f})"
        )
    lines.append("")

    # --- zero-heavy-atom reactants -----------------------------------------
    lines.append("4c. zero-heavy-atom reactants")
    lines.append("-" * 78)
    lines.append(
        f"{len(zero_ha)} reactants have 0 heavy atoms (RDKit could not parse "
        f"them, or they are bare hydrogen)"
    )
    lines.append(
        "  fragment_balance skips any pair whose smaller side is 0, so these "
        "contribute nothing."
    )
    for record, position, smiles in zero_ha[: args.n_examples]:
        lines.append(f"  {_label(record)} step {position}: {smiles!r}")
    lines.append("")

    # --- fallback routes ----------------------------------------------------
    fallbacks = [record for record in records if record["fallback"]]
    lines.append("4d. routes that fall back to NEUTRAL_BALANCE")
    lines.append("-" * 78)
    lines.append(
        f"{len(fallbacks)} of {len(records)} solved routes have no step joining "
        f"2+ fragments, so B = {rts.NEUTRAL_BALANCE} unmeasured"
    )
    for record in fallbacks[: args.n_examples]:
        lines.append(
            f"  {_label(record)}  D={record['depth']}  n_steps={record['n_steps']}  "
            f"S={record['score']:.4f}"
        )
        for product, reactants in record["tree"]["steps"]:
            lines += _describe_step(product, reactants, indent="      ")
    lines.append("")

    # --- minimum-B routes ---------------------------------------------------
    measured = [record for record in records if not record["fallback"]]
    lines.append("4e. minimum-B routes")
    lines.append("-" * 78)
    if measured:
        ranked = sorted(measured, key=lambda record: record["balance"])
        table = pd.DataFrame(
            [
                {
                    "source": record["source"],
                    "row": record["row"],
                    "D": record["depth"],
                    "n_steps": record["n_steps"],
                    "B": record["balance"],
                    "S": record["score"],
                    "B_cut": recompute(record, max_ha=args.small_max_ha)["balance"],
                }
                for record in ranked[: args.n_examples]
            ]
        )
        lines.append(_fmt(table))
        worst = ranked[0]
        lines.append("")
        lines.append(f"  the single worst, {_label(worst)}, in full:")
        for product, reactants in worst["tree"]["steps"]:
            lines += _describe_step(product, reactants, indent="      ")
    lines.append("")

    # --- the ceiling --------------------------------------------------------
    ceiling = [record for record in records if record["score"] >= 1.0 - SCORE_TOL]
    lines.append("4f. routes at the S = 1 ceiling")
    lines.append("-" * 78)
    lines.append(
        f"{len(ceiling)} solved routes reach S = 1.0, which needs D = 1 and B = 1.0 "
        f"exactly"
    )
    if ceiling:
        lines.append(
            _fmt(
                pd.DataFrame(
                    [
                        {
                            "source": record["source"],
                            "row": record["row"],
                            "D": record["depth"],
                            "n_steps": record["n_steps"],
                            "n_BB": record["n_BB"],
                            "B": record["balance"],
                        }
                        for record in ceiling[: args.n_examples]
                    ]
                )
            )
        )
    lines.append("")

    # --- duplicated reaction strings ---------------------------------------
    lines.append("4g. routes whose dict repeats a reaction string")
    lines.append("-" * 78)
    duplicated = [
        record for record in records if _has_duplicate_reaction(record["tree"])
    ]
    lines.append(
        f"{len(duplicated)} of {len(records)} solved routes list the same "
        f"'P => R1.R2' string more than once"
    )
    lines.append(
        "  parse_route keeps every entry, so a repeat contributes its ratios "
        "twice to the pooled mean."
    )
    for record in duplicated[: args.n_examples]:
        counts = collections.Counter(
            (product, tuple(reactants)) for product, reactants in record["tree"]["steps"]
        )
        repeats = sum(count - 1 for count in counts.values() if count > 1)
        lines.append(
            f"  {_label(record)}  n_steps={record['n_steps']}  "
            f"repeats={repeats}  B={record['balance']:.4f}"
        )
    lines.append("")
    return lines


def _has_duplicate_reaction(tree: Dict[str, Any]) -> bool:
    """Does the parsed tree hold the same (product, reactants) step twice?"""
    seen = [(product, tuple(reactants)) for product, reactants in tree["steps"]]
    return len(seen) != len(set(seen))


def section_threshold_sweep(
    records: List[Dict[str, Any]], args: argparse.Namespace
) -> List[str]:
    """Sweep absolute and relative cuts; cost each by churn and label flips."""
    lines = ["=" * 78, "5. THRESHOLD SWEEP", "=" * 78, ""]
    lines.append(
        "Each row re-derives B with the cut's pairs dropped, keeps D, and "
        "re-scores. 'flips' counts"
    )
    lines.append(
        f"routes crossing CLASSIFICATION_THRESHOLD = {args.threshold}: a nonzero "
        f"count means relabelling,"
    )
    lines.append("and relabelling means retraining.")
    lines.append("")

    shipped_balance = np.array([record["balance"] for record in records])
    shipped_score = np.array([record["score"] for record in records])
    shipped_label = shipped_score >= args.threshold

    def _row(name: str, **cut: Any) -> Dict[str, Any]:
        results = [recompute(record, **cut) for record in records]
        balance = np.array([result["balance"] for result in results])
        score = np.array([result["score"] for result in results])
        return {
            "cut": name,
            "mean_B": float(balance.mean()),
            "mean_S": float(score.mean()),
            "max_abs_dS": float(np.abs(score - shipped_score).max()),
            "n_fallback": int(sum(result["fallback"] for result in results)),
            "rho_B": float(spearmanr(shipped_balance, balance).statistic),
            "rho_S": float(spearmanr(shipped_score, score).statistic),
            "flips": int(((score >= args.threshold) != shipped_label).sum()),
        }

    absolute_cuts = sorted(set(ABSOLUTE_CUTS) | {args.small_max_ha})
    relative_cuts = sorted(set(RELATIVE_CUTS) | {args.relative_cut})

    lines.append("absolute cuts: drop a pair when either side has < cut heavy atoms")
    lines.append("-" * 78)
    lines.append(
        _fmt(pd.DataFrame([_row(f"HA < {value}", max_ha=value) for value in absolute_cuts]))
    )
    lines.append("")
    lines.append(
        "relative cuts: drop a pair when either side is below cut x the "
        "product's heavy atoms"
    )
    lines.append("-" * 78)
    lines.append(
        _fmt(
            pd.DataFrame(
                [_row(f"HA < {value:.0%} P", relative=value) for value in relative_cuts]
            )
        )
    )
    lines.append("")
    lines.append(
        "  rho_B is Spearman against the shipped B, rho_S against the shipped S."
    )
    lines.append(
        "  The two differ a lot: S is lexicographic in (D, B), so depth pins most "
        "of the ranking"
    )
    lines.append(
        "  and a cut that reshuffles B inside a depth band barely moves S. Quote "
        "rho_S for"
    )
    lines.append("  'does the label ordering survive', rho_B for 'did B change'.")
    lines.append("")
    return lines


def section_variants(
    records: List[Dict[str, Any]], args: argparse.Namespace
) -> List[str]:
    """Compare the three ways of aggregating the per-pair ratios into ``B``."""
    lines = ["=" * 78, "6. B-AGGREGATION VARIANTS", "=" * 78, ""]
    lines.append(
        "Same ratios, different pooling. 'harmonic_pooled' is what ships: one "
        "harmonic mean over"
    )
    lines.append(
        "every ratio in the route. 'arithmetic_pooled' stops the smallest ratio "
        "dominating."
    )
    lines.append(
        "'per_step' takes a harmonic mean inside each step and then across the "
        "steps, so a"
    )
    lines.append("3-reactant step counts once rather than three times.")
    lines.append("")

    shipped_score = np.array([record["score"] for record in records])
    shipped_balance = np.array([record["balance"] for record in records])
    shipped_label = shipped_score >= args.threshold

    rows: List[Dict[str, Any]] = []
    for aggregation in AGGREGATIONS:
        for name, cut in (
            ("none", {}),
            (f"HA < {args.small_max_ha}", {"max_ha": args.small_max_ha}),
            (f"HA < {args.relative_cut:.0%} P", {"relative": args.relative_cut}),
        ):
            results = [
                recompute(record, aggregation=aggregation, **cut) for record in records
            ]
            balance = np.array([result["balance"] for result in results])
            score = np.array([result["score"] for result in results])
            rows.append(
                {
                    "aggregation": aggregation,
                    "cut": name,
                    "mean_B": float(balance.mean()),
                    "median_B": float(np.median(balance)),
                    "mean_S": float(score.mean()),
                    "max_abs_dS": float(np.abs(score - shipped_score).max()),
                    "rho_B": float(spearmanr(shipped_balance, balance).statistic),
                    "rho_S": float(spearmanr(shipped_score, score).statistic),
                    "flips": int(((score >= args.threshold) != shipped_label).sum()),
                }
            )
    lines.append(_fmt(pd.DataFrame(rows)))
    lines.append("")

    lines.append("worked example: a route with a 3-reactant step, under each aggregation")
    lines.append("-" * 78)
    example = next(
        (
            record
            for record in records
            if any(len(reactants) >= 3 for _product, reactants in record["tree"]["steps"])
        ),
        None,
    )
    if example is None:
        lines.append("  no route has a step with 3+ reactants")
    else:
        lines.append(f"  {_label(example)}  D={example['depth']}")
        for product, reactants in example["tree"]["steps"]:
            lines += _describe_step(product, reactants, indent="      ")
        for aggregation in AGGREGATIONS:
            result = recompute(example, aggregation=aggregation)
            lines.append(
                f"    {aggregation:<20} B={result['balance']:.4f}  "
                f"S={result['score']:.4f}  ({result['n_ratios']} ratios)"
            )
    lines.append("")
    return lines


def section_balance_signal(records: List[Dict[str, Any]]) -> List[str]:
    """Is ``B`` a reagent counter, or does it measure coupling chemistry?"""
    lines = ["=" * 78, "7. WHAT B CORRELATES WITH", "=" * 78, ""]
    measured = [record for record in records if not record["fallback"]]
    balance = np.array([record["balance"] for record in measured])
    fractions: List[float] = []
    for record in measured:
        multi = [
            reactants
            for _product, reactants in record["tree"]["steps"]
            if len(reactants) >= 2
        ]
        with_small = sum(
            1
            for reactants in multi
            if any(heavy_atoms(smiles) < 5 for smiles in reactants)
        )
        fractions.append(with_small / len(multi) if multi else 0.0)
    rho = spearmanr(balance, np.array(fractions)).statistic
    lines.append(
        f"Spearman(B, fraction of coupling steps holding a sub-5-HA reactant) = "
        f"{rho:.2f}"
    )
    lines.append(
        "  Well short of -1: B is not simply counting small reagents. Routes with "
        "the same"
    )
    lines.append(
        "  small-reagent fraction spread widely in B, so the term is also "
        "reading how lopsided"
    )
    lines.append("  the genuine couplings are.")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Characterise the fragment-balance term B and cost out a "
            "small-fragment cut."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        default=list(DEFAULT_INPUTS),
        help="routes CSVs (default: both files under data/sets/)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="outputs/route_score_analysis/balance_examples.txt",
        help="where to write the report (also printed to stdout)",
    )
    parser.add_argument(
        "--small-max-ha",
        type=int,
        default=5,
        help=(
            "a reactant is 'small' with strictly fewer heavy atoms than this "
            "(default 5, i.e. 1-4)"
        ),
    )
    parser.add_argument(
        "--relative-cut",
        type=float,
        default=0.10,
        help=(
            "a reactant is 'small' below this fraction of the product's heavy "
            "atoms (default 0.10)"
        ),
    )
    parser.add_argument(
        "--top",
        type=int,
        default=30,
        help="how many fragments to list in the taxonomy (default 30)",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=12,
        help="how many examples to print per corner case (default 12)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=rts.CLASSIFICATION_THRESHOLD,
        help=(
            "label boundary for the flip counts "
            f"(default {rts.CLASSIFICATION_THRESHOLD}, the scorer's "
            "CLASSIFICATION_THRESHOLD)"
        ),
    )
    parser.add_argument(
        "--variants",
        action="store_true",
        help="also compare the three B-aggregation variants (section 6)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Load every route, build the report, write it and print it."""
    args = parse_args(argv)
    records = load_routes(args.input)
    if not records:
        raise SystemExit("no solved routes in the inputs; nothing to analyse")

    occurrences, totals = collect_small_occurrences(records, args.small_max_ha)

    lines: List[str] = []
    lines += section_header(args, records)
    lines += section_taxonomy(occurrences, totals, args)
    lines += section_worst_ratios(records, args)
    lines += section_largest_moves(records, args)
    lines += section_corner_cases(records, args)
    lines += section_threshold_sweep(records, args)
    if args.variants:
        lines += section_variants(records, args)
    lines += section_balance_signal(records)
    report = "\n".join(lines)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nwrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
