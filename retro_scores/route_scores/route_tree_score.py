"""
retro_scores/route_scores/route_tree_score.py
=============================================
Route extraction and synthesizability scoring from a single retrosynthesis route
tree.

Score
-----
::

    S(D, B) = 1 / (D + 1 - B)

``D``
    Route depth: the longest linear sequence, counted in reactions, along the
    critical path from the target down to a building block. Minimum 1.
``B``
    Fragment balance in [0, 1]: the harmonic mean, over every step that joins two
    or more fragments, of that step's largest reactant against the summed size of
    all its other reactants, as ``min/max`` of the two heavy-atom counts. 1 means
    every coupling joins a fragment to an equally large counterpart; values near 0
    mean a small fragment was added to a much larger one. A step with three or
    more reactants is read as "one fragment plus everything else" and contributes
    a single ratio, so arity does not change how much a step weighs. The harmonic
    mean is dominated by the smallest ratio, so one very lopsided coupling pulls
    ``B`` down even when the rest of the route is balanced.

Because ``B`` is bounded in [0, 1], a route of depth ``D`` scores inside
``(1/(D + 1), 1/D]``. Adjacent bands meet at ``1/(D + 1)`` but do not overlap:
every ratio entering ``B`` is strictly positive, so ``B > 0`` and the lower bound
is never attained, while depth ``D + 1`` cannot exceed it. A deeper route
therefore cannot match or outscore a shallower one, whatever its balance -- the
depth inversion of the previous weighted-sum score is gone by construction.
Depth dominates; balance orders routes within a depth.

The score is therefore **lexicographic in (D, B)**: depth picks the band, balance
orders strictly within it (at fixed ``D``, ``S`` is a strictly increasing function
of ``B``), and ``B`` carries no weight at all across depths. Read ``B`` as an exact
tiebreaker among equally deep routes, not as a term competing with depth.

Tiers
-----
The ``resolved`` flag decides the tier, because an empty route is ambiguous: it
marks both the best case (nothing to synthesise) and the worst (no route found).

===========================  ==================  =========================
``resolved`` / route         tier                score
===========================  ==================  =========================
True, route empty            ``purchasable``     ``PURCHASABLE_SCORE`` (1.0)
True, route non-empty        ``solved``          ``S(D, B)``, in (0, 1]
False, route empty           ``unsolved``        ``UNRESOLVED_SCORE`` (0.0)
False, route non-empty       ``partial``         ``UNRESOLVED_SCORE`` (0.0)
===========================  ==================  =========================

So the whole scale is [0, 1]: purchasable sits at its top and unresolved at its
bottom, with every solved route in between. The two anchors are *inclusive*
bounds, not strict ones -- a perfectly balanced one-step route attains
``S(1, 1) = 1`` and so ties the purchasable anchor, which is deliberate: a
molecule that needs one balanced coupling and one that needs no synthesis at all
are both as easy as this scale can express. Nothing can outscore either, and
only an unresolved route scores 0, since ``S > 0`` for every route.

Usage
-----
Needs RDKit for the heavy-atom counts; there is deliberately no approximate
fallback, since a wrong atom count silently corrupts ``B``.

::

    python retro_scores/route_scores/route_tree_score.py \\
        --input data/sets/routes_test.csv data/sets/routes_train_val.csv \\
        --output-dir outputs/route_score_analysis --report --make-plots

Every input needs a route column (``{depth: [['P => R1.R2', label], ...]}``, as a
dict or its string repr) and a boolean ``resolved`` column. Each one is written
back to ``--output-dir`` as ``<stem>_scored.csv``: the input plus
``synthesizability``, ``score_tier``, ``score_note`` and the ``struct_*``
component columns, with any of those the input already carried renamed to
``<name>_previous`` first, so an earlier run's values stay readable but never
pass for this run's. The inputs themselves are never modified. ``--report`` writes
one ``report.txt`` over all inputs together, with a per-file breakdown;
``--make-plots`` writes the component and score PNGs beside it.

Importable: :func:`score_route` scores one route, :func:`score_dataframe` a whole
table, and :func:`parse_route` returns the route tree other scripts build on.
"""
from __future__ import annotations

import argparse
import ast
import statistics
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

try:  # RDKit is required at scoring time, not at import time.
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
except ImportError:  # pragma: no cover - exercised only in RDKit-less envs
    Chem = None

#: Score for a molecule that needs no synthesis (resolved, empty route). Equal to
#: the ceiling of the solved range, ``S(1, 1) = 1``, so it is an inclusive upper
#: bound: a perfectly balanced one-step route ties it rather than falling below.
PURCHASABLE_SCORE = 1.0
#: Score for a molecule whose route search did not resolve.
UNRESOLVED_SCORE = 0.0
#: Balance used when a route has no step joining 2+ fragments, so no ratio exists.
NEUTRAL_BALANCE = 0.5
#: The boundary the paper classifies on. Carried over from the previous label and
#: **under review, not a tuned value**: no route of depth 2 or more can reach it,
#: since that band tops out at 0.5, so on this scale it is close to a test for
#: ``depth == 1``. The report's "target structure" section quantifies that.
CLASSIFICATION_THRESHOLD = 0.7
#: Scores are floats, so "attains the observed maximum" needs a tolerance.
SCORE_TOL = 1e-12

#: Columns this scorer writes outside the ``struct_`` prefix it also owns.
#: :func:`archive_previous_columns` moves any of these already on an input aside.
OWNED_COLUMNS = ("synthesizability", "score_tier", "score_note")

#: Component columns written by :func:`score_dataframe`, in output order.
COMPONENT_COLUMNS = (
    "n_steps",
    "n_BB",
    "depth",
    "balance",
    "balance_ratios",
    "balance_fallback",
    "n_couplings",
    "coupling_fraction",
)


# ---------------------------------------------------------------------------
# Route extraction
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def heavy_atoms(smiles: str) -> int:
    """Heavy-atom count of *smiles*, or 0 if RDKit cannot parse it."""
    if Chem is None:
        raise ImportError(
            "RDKit is required to score routes (heavy-atom counts feed the balance "
            "term). Activate the scoring environment, e.g. `mamba activate env-retrotac`."
        )
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumHeavyAtoms() if mol is not None else 0


def parse_route(route: Optional[Dict[Any, Sequence[Any]]]) -> Dict[str, Any]:
    """Turn a ``{depth: [['P => R1.R2', label], ...]}`` dict into a route tree.

    Returns a dict with ``steps`` (a list of ``(product, [reactants])`` pairs in
    input order), the ``products``, ``reactants``, ``leaves`` (reactants that are
    never a product, i.e. the building blocks) and ``roots`` sets, and ``target``
    (the root with the longest path, or None when the route has no root).

    Reactants are split on ``.``, which also separates the components of a salt
    or a mixture in SMILES. A salt reactant therefore reads as two reactants,
    which turns a unimolecular step into a "coupling" and feeds a counter-ion
    ratio into the balance term.
    """
    steps: List[Tuple[str, List[str]]] = []
    products: Set[str] = set()
    reactants: Set[str] = set()

    for entries in (route or {}).values():
        for entry in entries:
            reaction = entry[0] if isinstance(entry, (list, tuple)) else entry
            if "=>" not in str(reaction):
                continue
            product_part, reactant_part = str(reaction).split("=>", 1)
            product = product_part.strip()
            these = [token.strip() for token in reactant_part.split(".") if token.strip()]
            if not product or not these:
                continue
            steps.append((product, these))
            products.add(product)
            reactants.update(these)

    roots = products - reactants
    tree: Dict[str, Any] = {
        "steps": steps,
        "products": products,
        "reactants": reactants,
        "leaves": reactants - products,
        "roots": roots,
        "target": None,
    }
    # Several roots mean the route dict holds disconnected fragments; take the
    # deepest one so the choice is deterministic (the old code took an arbitrary
    # set element, which varied between processes).
    if roots:
        tree["target"] = max(sorted(roots), key=lambda root: _longest_path(tree, root))
    return tree


def _longest_path(tree: Dict[str, Any], start: str) -> int:
    """Longest path from *start* to a leaf, counted in reactions."""
    children: Dict[str, List[str]] = {}
    for product, reactants in tree["steps"]:
        children.setdefault(product, []).extend(reactants)

    done: Dict[str, int] = {}
    visiting: Set[str] = set()

    def walk(node: str) -> int:
        if node not in children:  # a leaf: no reaction makes it
            return 0
        if node in done:
            return done[node]
        if node in visiting:  # cyclic route: stop rather than recurse forever
            return 0
        visiting.add(node)
        longest = 1 + max(walk(child) for child in children[node])
        visiting.discard(node)
        done[node] = longest
        return longest

    return walk(start)


def route_depth(tree: Dict[str, Any]) -> int:
    """Route depth ``D``: the longest linear sequence in reactions, at least 1.

    Equal to the planner's ``resolvedDepth`` on all but one of the 16,318 routes
    in ``data/sets/``. A one-step route has ``D = 1``. A route with no root (only
    possible if it is cyclic) also reports 1; :func:`score_dataframe` counts
    those so they stay visible rather than silently scoring well.
    """
    target = tree["target"]
    return max(1, _longest_path(tree, target) if target else 0)


def fragment_balance(tree: Dict[str, Any]) -> Tuple[Optional[float], int]:
    """Fragment balance ``B`` and the number of ratios behind it.

    Each step that joins 2+ fragments contributes exactly **one** ratio: its
    largest reactant against the *combined* size of all the others, in heavy
    atoms. Writing ``L`` for the largest count and ``R`` for the sum of the rest,
    the ratio is ``min(L, R) / max(L, R)``, which is in ``(0, 1]`` whichever side
    is bigger -- and ``R`` genuinely can exceed ``L``, e.g. three 30-atom
    reactants give ``L = 30``, ``R = 60`` and a ratio of 0.5. On a two-reactant
    step this is exactly the old ``min/max`` of the pair, so bimolecular steps
    (the vast majority) are unchanged; what changes is that a step with three or
    more reactants is now read as "one fragment plus everything else" and gets a
    single vote in the mean rather than one per pair.

    The route's ``B`` is the harmonic mean of those per-step ratios, so one very
    lopsided coupling still pulls it down. Unimolecular steps contribute nothing
    and are not counted. A reactant RDKit cannot parse counts 0 heavy atoms and
    so adds nothing to ``R``; a step is skipped entirely when either side comes
    out at 0, since no meaningful ratio exists. Returns ``(None, 0)`` when no
    ratio could be formed at all, so the caller can apply
    :data:`NEUTRAL_BALANCE` and record that it did.

    Args:
        tree: a route tree from :func:`parse_route`.

    Returns:
        ``(B, n_ratios)`` with one ratio per contributing step, or ``(None, 0)``.
    """
    ratios: List[float] = []
    for _product, reactants in tree["steps"]:
        if len(reactants) < 2:
            continue
        # Largest fragment vs the summed rest: the step's "one piece plus
        # everything else" view, taken min/max so the ratio stays in (0, 1]
        # even when the combined small fragments outweigh the largest one.
        counts = sorted((heavy_atoms(smiles) for smiles in reactants), reverse=True)
        largest, rest = counts[0], sum(counts[1:])
        if largest <= 0 or rest <= 0:
            continue
        ratios.append(min(largest, rest) / max(largest, rest))
    if not ratios:
        return None, 0
    return statistics.harmonic_mean(ratios), len(ratios)


def route_score(depth: int, balance: float) -> float:
    """``S(D, B) = 1 / (D + 1 - B)`` for a route of depth *depth* and balance *balance*."""
    return 1.0 / (max(1, depth) + 1.0 - balance)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_route(
    resolved: bool,
    route: Optional[Dict[Any, Sequence[Any]]],
) -> Dict[str, Any]:
    """Score one route and return its tier, score and components.

    Keys: ``tier``, ``note``, ``synthesizability``, plus every name in
    :data:`COMPONENT_COLUMNS` (None for the tiers that have no tree to measure).
    """
    empty = not route
    if resolved and empty:
        return _result("purchasable", "molecule purchasable as-is", PURCHASABLE_SCORE)
    if not resolved:
        tier, note = ("unsolved", "no route found") if empty else (
            "partial",
            "partial route (not all leaves in stock)",
        )
        return _result(tier, note, UNRESOLVED_SCORE)

    tree = parse_route(route)
    if not tree["steps"]:  # route column held something unparseable
        return _result("unsolved", "route could not be parsed", UNRESOLVED_SCORE)

    depth = route_depth(tree)
    balance, n_ratios = fragment_balance(tree)
    fallback = balance is None
    if fallback:
        balance = NEUTRAL_BALANCE
    couplings = sum(1 for _product, reactants in tree["steps"] if len(reactants) >= 2)
    n_steps = len(tree["steps"])

    return _result(
        "solved",
        "fully solved",
        route_score(depth, balance),
        n_steps=n_steps,
        n_BB=len(tree["leaves"]),
        depth=depth,
        balance=balance,
        balance_ratios=n_ratios,
        balance_fallback=fallback,
        n_couplings=couplings,
        coupling_fraction=couplings / n_steps,
        no_target=tree["target"] is None,
        multi_root=len(tree["roots"]) > 1,
    )


def _result(tier: str, note: str, score: float, **components: Any) -> Dict[str, Any]:
    """Assemble one result dict, defaulting every unmeasured component to None."""
    result: Dict[str, Any] = {"tier": tier, "note": note, "synthesizability": score}
    result.update(dict.fromkeys(COMPONENT_COLUMNS))
    result.update({"no_target": False, "multi_root": False})
    result.update(components)
    return result


def parse_route_cell(raw: Any) -> Dict[Any, Sequence[Any]]:
    """Read one route cell: a dict already, its string repr, or a blank/NaN cell."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def archive_previous_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename every column this scorer owns to ``<name>_previous``.

    The scorer owns the ``struct_`` prefix and :data:`OWNED_COLUMNS`. An input
    already carrying a label from an earlier run would otherwise come out with
    old and new values side by side under one prefix -- some overwritten in
    place, some left untouched and stale -- and a stale ``struct_fragment_balance``
    next to a fresh ``struct_balance`` is indistinguishable from a current
    column. Renaming keeps the old values available for the report's
    old-against-new comparison without letting them pass for current.

    Renaming the whole namespace rather than a list of known names means a
    column from an older scorer this version has never heard of is archived too.
    A column whose ``_previous`` name is already taken is left alone, so a third
    run overwrites its own stale column instead of clobbering the archive.
    """
    renames = {
        name: f"{name}_previous"
        for name in frame.columns
        if (name.startswith("struct_") or name in OWNED_COLUMNS)
        and not name.endswith("_previous")
        and f"{name}_previous" not in frame.columns
    }
    return frame.rename(columns=renames) if renames else frame


def score_dataframe(
    frame: pd.DataFrame,
    route_col: str = "route",
    resolved_col: str = "resolved",
) -> pd.DataFrame:
    """Add ``synthesizability``, ``score_tier``, ``score_note`` and ``struct_*`` columns."""
    results = [
        score_route(bool(row[resolved_col]), parse_route_cell(row[route_col]))
        for _index, row in frame.iterrows()
    ]

    scored = frame.copy()
    scored["synthesizability"] = [r["synthesizability"] for r in results]
    for name in COMPONENT_COLUMNS:
        scored[f"struct_{name}"] = [r[name] for r in results]
    scored["score_tier"] = [r["tier"] for r in results]
    scored["score_note"] = [r["note"] for r in results]

    # Data-quality flags, reported but not written out: a route with no root is
    # cyclic, and several roots mean disconnected fragments in one route dict.
    scored.attrs["n_no_target"] = sum(1 for r in results if r["no_target"])
    scored.attrs["n_multi_root"] = sum(1 for r in results if r["multi_root"])
    return scored


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _describe(series: pd.Series, label: str) -> str:
    """One block of summary statistics for *series*."""
    clean = series.dropna()
    if clean.empty:
        return f"\n{label}: no values"
    return f"\n{label} (n={len(clean)}):\n{clean.describe().to_string()}"


def eta_squared(values: pd.Series, groups: pd.Series) -> float:
    """One-way ANOVA eta-squared: between-group variance over total variance.

    The share of *values*' variance explained by *groups* alone. Returns NaN when
    *values* does not vary, so a degenerate column reports nothing rather than
    dividing by zero.
    """
    frame = pd.DataFrame({"y": values, "g": groups}).dropna()
    if frame.empty:
        return float("nan")
    grand = frame["y"].mean()
    ss_total = ((frame["y"] - grand) ** 2).sum()
    if ss_total == 0:
        return float("nan")
    ss_between = (
        frame.groupby("g")["y"]
        .agg(["size", "mean"])
        .eval("size * (mean - @grand) ** 2")
        .sum()
    )
    return ss_between / ss_total


def _target_structure(scored: pd.DataFrame, routes: pd.DataFrame) -> List[str]:
    """The "target structure" block: what the label is actually made of.

    Three things a reader of the paper needs, none of them visible from the
    score distribution alone: how much of the label is just depth, how the
    :data:`CLASSIFICATION_THRESHOLD` behaves on this scale, and the per-depth
    score ceiling that explains why.
    """
    lines = ["", "=" * 72, "target structure", "=" * 72]
    n = len(scored)

    # 1. How much of the label is depth alone.
    lines.append("")
    lines.append("(a) share of the label's variance explained by route depth alone")
    lines.append("    (one-way ANOVA eta-squared of the label by struct_depth,")
    lines.append(f"     tier=solved, n={len(routes)})")
    lines.append("")
    eta_new = eta_squared(routes["synthesizability"], routes["struct_depth"])
    lines.append(f"  new score  S = 1/(D+1-B) : {eta_new * 100:.2f}%")
    if "synthesizability_previous" in routes.columns:
        # Same rows and the same groups, so the two percentages are comparable.
        eta_old = eta_squared(routes["synthesizability_previous"], routes["struct_depth"])
        lines.append(f"  previous score           : {eta_old * 100:.2f}%")
        lines.append("  (the same rows and the same depth groups for both labels)")
    lines.append("")
    lines.append("  B only moves S inside the band (1/(D+1), 1/D] and cannot cross a")
    lines.append("  depth boundary, so the new label is close to a restatement of D.")
    lines.append("  That is the intended price of removing the depth inversion.")

    # 2. The classification boundary, which the scale change has moved under us.
    above_new = scored["synthesizability"] > CLASSIFICATION_THRESHOLD
    lines.append("")
    lines.append(f"(b) rows above the {CLASSIFICATION_THRESHOLD} classification boundary "
                 f"(strictly greater), of all {n}")
    lines.append("")
    lines.append(f"  new score      : {int(above_new.sum()):>6} rows  ({above_new.mean() * 100:.2f}%)")
    if "synthesizability_previous" in scored.columns:
        above_old = scored["synthesizability_previous"] > CLASSIFICATION_THRESHOLD
        lines.append(f"  previous score : {int(above_old.sum()):>6} rows  "
                     f"({above_old.mean() * 100:.2f}%)")
    lines.append("")
    lines.append("  new score, by tier:")
    breakdown = (
        scored.assign(_above=above_new)
        .groupby("score_tier")
        .agg(rows=("_above", "size"), above=("_above", "sum"))
    )
    for tier, row in breakdown.iterrows():
        share = row["above"] / row["rows"] * 100 if row["rows"] else 0.0
        lines.append(f"    {tier:<12} {int(row['above']):>5} of {int(row['rows']):>5} rows "
                     f"({share:>6.2f}% of tier, {row['above'] / n * 100:>5.2f}% of all)")

    # 3. The per-depth ceiling that explains (b): B <= 1, so max S at depth D is 1/D.
    lines.append("")
    lines.append("(c) maximum attainable score per depth, S(D, B=1) = 1/D")
    lines.append("")
    ceilings = (
        routes.groupby("struct_depth")
        .agg(n=("synthesizability", "size"), S_observed_max=("synthesizability", "max"))
        .assign(S_attainable_max=lambda f: 1.0 / f.index,
                clears_threshold=lambda f: f["S_attainable_max"] > CLASSIFICATION_THRESHOLD)
    )
    lines.append(ceilings.round(4).to_string())
    cleared = [int(d) for d in ceilings.index[ceilings["clears_threshold"]]]
    lines.append("")
    lines.append(
        f"  Only depth {cleared} can reach {CLASSIFICATION_THRESHOLD} at all: depth 2 "
        f"tops out at {1 / 2:.1f} and every deeper band is lower."
    )
    lines.append(f"  So on this scale \"above {CLASSIFICATION_THRESHOLD}\" is close to a test for")
    lines.append(
        f"  depth == 1 (plus the purchasable anchor at {PURCHASABLE_SCORE}), which is not the"
    )
    lines.append("  decision the previous label's boundary encoded. Re-choose it on the")
    lines.append("  new scale: the band edges 1/D are the principled candidates (0.5 is")
    lines.append("  the D=1/D=2 divide, 0.3333 the D=2/D=3 divide).")

    # 4. What the top of the solved range actually looks like. The ceiling is a
    #    point mass, not a tail: S = 1 needs D = 1 *and* B = 1 exactly, so the
    #    routes that reach it are the handful of perfectly balanced one-step
    #    couplings rather than a smooth approach to the bound.
    solved = routes["synthesizability"]
    observed_max = float(solved.max())
    at_max = int((solved >= observed_max - SCORE_TOL).sum())
    below = solved[solved < observed_max - SCORE_TOL]
    lines.append("")
    lines.append("(d) the top of the solved range (the purchasable anchor aside)")
    lines.append("")
    lines.append(f"  observed maximum : {observed_max:.6f}, attained by {at_max} of "
                 f"{len(solved)} solved routes")
    if not below.empty:
        lines.append(f"  next distinct S  : {float(below.max()):.6f}")
    for cut in (0.9, CLASSIFICATION_THRESHOLD):
        above = routes[solved > cut]
        depths = sorted(int(d) for d in above["struct_depth"].unique())
        lines.append(f"  S > {cut:<4.4g}        : {len(above):>6} routes, depths {depths}")
    lines.append("")
    lines.append("  The maximum is a point mass at a reachable bound, not an asymptote:")
    lines.append("  S = 1 needs D = 1 and B = 1 exactly, so only perfectly balanced")
    lines.append("  one-step couplings attain it.")
    return lines


def build_report(scored: pd.DataFrame) -> str:
    """Render the statistics report written to ``report.txt`` and printed to stdout."""
    lines: List[str] = ["=" * 72, "route score report: S(D, B) = 1 / (D + 1 - B)", "=" * 72]
    n = len(scored)
    lines.append(f"rows: {n}")
    lines.append(
        f"anchors: purchasable={PURCHASABLE_SCORE}  unresolved={UNRESOLVED_SCORE}  "
        f"fallback balance={NEUTRAL_BALANCE}"
    )

    counts = scored["score_tier"].value_counts()
    percent = (counts / n * 100).round(2)
    lines.append("\ntier counts:")
    lines.append(pd.DataFrame({"n": counts, "%": percent}).to_string())

    if "source" in scored.columns and scored["source"].nunique() > 1:
        lines.append("\nper input file:")
        lines.append(
            scored.pivot_table(index="source", columns="score_tier",
                               values="synthesizability", aggfunc="size", fill_value=0)
            .assign(mean_score=scored.groupby("source")["synthesizability"].mean().round(4))
            .to_string()
        )

    lines.append(_describe(scored["synthesizability"], "final score, all rows"))
    routes = scored[scored["score_tier"] == "solved"]
    lines.append(_describe(routes["synthesizability"], "final score, scored routes only"))

    lines.append("\nscore by tier:")
    lines.append(
        scored.groupby("score_tier")["synthesizability"]
        .agg(["count", "min", "mean", "max"])
        .round(4)
        .to_string()
    )

    if not routes.empty:
        lines.append(_describe(routes["struct_depth"], "component D (route depth)"))
        lines.append(_describe(routes["struct_balance"], "component B (fragment balance)"))
        lines.append(_describe(routes["struct_n_steps"], "steps per route"))
        lines.append(_describe(routes["struct_coupling_fraction"], "coupling fraction"))

        lines.append("\nscore and balance by depth, with the analytic band (1/(D+1), 1/D]:")
        by_depth = routes.groupby("struct_depth").agg(
            n=("synthesizability", "size"),
            B_mean=("struct_balance", "mean"),
            S_min=("synthesizability", "min"),
            S_mean=("synthesizability", "mean"),
            S_max=("synthesizability", "max"),
        )
        by_depth["band_low"] = 1.0 / (by_depth.index + 1)
        by_depth["band_high"] = 1.0 / by_depth.index
        lines.append(by_depth.round(4).to_string())

        # By construction no deeper route can outscore a shallower one; verify it.
        depths = sorted(by_depth.index)
        inversions = [
            (shallow, deep)
            for shallow, deep in zip(depths, depths[1:])
            if by_depth.loc[deep, "S_max"] >= by_depth.loc[shallow, "S_min"]
        ]
        lines.append(
            "\ndepth monotonicity: "
            + ("no inversions between adjacent depths" if not inversions
               else f"INVERSIONS between depths {inversions}")
        )

        n_fallback = int(routes["struct_balance_fallback"].sum())
        lines.append(
            f"\nbalance fallback (no step with 2+ reactants): {n_fallback} "
            f"({100 * n_fallback / len(routes):.2f}% of scored routes)"
        )
        lines.append(_describe(routes["struct_balance_ratios"], "coupling steps behind B"))

    lines.append(
        f"\ndata-quality flags: cyclic routes with no root="
        f"{scored.attrs.get('n_no_target', 0)}, "
        f"routes with several roots={scored.attrs.get('n_multi_root', 0)}"
    )

    # The previous score, where the input still carries it, so the relabelling is visible.
    if "synthesizability_previous" in scored.columns:
        both = scored[["synthesizability", "synthesizability_previous"]].dropna()
        if len(both) > 1:
            lines.append(
                f"\nagainst the previous score (n={len(both)}): "
                f"pearson={both.corr().iloc[0, 1]:.4f}, "
                f"spearman={both.corr(method='spearman').iloc[0, 1]:.4f}"
            )
            lines.append(_describe(scored["synthesizability_previous"], "previous score"))

    if not routes.empty:
        lines.extend(_target_structure(scored, routes))

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def save_plots(scored: pd.DataFrame, output_dir: Path, stem: str = "route_score") -> List[Path]:
    """Save component and score plots as PNGs; returns the paths written."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "--make-plots needs matplotlib, which ships with the 'training' extra "
            "(uv sync --extra training)."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    routes = scored[scored["score_tier"] == "solved"]
    written: List[Path] = []

    def finish(fig, name: str) -> None:
        fig.tight_layout()
        path = output_dir / f"{stem}_{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    # 1. The components and the final score, one panel each.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    fig.suptitle("score components and final score")
    panels = [
        (routes["struct_depth"], "D (route depth)", "depth"),
        (routes["struct_balance"], "B (fragment balance)", "balance"),
        (routes["struct_n_steps"], "steps per route", "steps"),
        (routes["struct_coupling_fraction"], "coupling fraction", "fraction"),
        (routes["synthesizability"], "S, scored routes", "score"),
        (scored["synthesizability"], "S, all rows incl. anchors", "score"),
    ]
    for axis, (values, title, xlabel) in zip(axes.flat, panels):
        axis.hist(pd.to_numeric(values, errors="coerce").dropna(), bins=25,
                  color="steelblue", edgecolor="white")
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("count")
    finish(fig, "components")

    # 2. How the two components combine: the non-overlapping depth bands.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    depths = sorted(routes["struct_depth"].dropna().unique())

    axes[0].boxplot([routes.loc[routes["struct_depth"] == d, "synthesizability"] for d in depths],
                    tick_labels=[int(d) for d in depths])
    axes[0].plot(range(1, len(depths) + 1), [1 / d for d in depths], "r--", label="1/D (band top)")
    axes[0].plot(range(1, len(depths) + 1), [1 / (d + 1) for d in depths], "r:",
                 label="1/(D+1) (band floor)")
    axes[0].set(title="score by depth", xlabel="D", ylabel="S")
    axes[0].legend(fontsize=8)

    scatter = axes[1].scatter(routes["struct_balance"], routes["synthesizability"],
                              c=routes["struct_depth"], cmap="viridis", s=6, alpha=0.5)
    axes[1].set(title="score vs balance, coloured by depth", xlabel="B", ylabel="S")
    fig.colorbar(scatter, ax=axes[1], label="D")

    axes[2].boxplot([routes.loc[routes["struct_depth"] == d, "struct_balance"] for d in depths],
                    tick_labels=[int(d) for d in depths])
    axes[2].set(title="balance by depth", xlabel="D", ylabel="B")
    finish(fig, "score_surface")

    # 3. Tier composition, since two tiers are fixed anchors rather than scores.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = scored["score_tier"].value_counts()
    axes[0].bar(counts.index, counts.values, color="steelblue")
    axes[0].set(title="rows per tier", ylabel="count")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].hist(scored["synthesizability"], bins=40, color="steelblue", edgecolor="white")
    axes[1].set(title="final score, all tiers", xlabel="S", ylabel="count")
    axes[1].set_yscale("log")
    finish(fig, "tiers")

    # 4. Old against new, where the input still carries the previous label.
    if "synthesizability_previous" in scored.columns:
        fig, axis = plt.subplots(figsize=(5.5, 5))
        axis.scatter(scored["synthesizability_previous"], scored["synthesizability"],
                     s=6, alpha=0.4, color="steelblue")
        axis.set(title="new score vs previous score", xlabel="previous", ylabel="new")
        finish(fig, "vs_previous")

    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Score retrosynthesis routes with S(D, B) = 1 / (D + 1 - B).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", nargs="+", required=True,
                        help="one or more route CSVs; each is scored separately")
    parser.add_argument("--output-dir", "-o", default="outputs/route_score_analysis",
                        help="directory for the scored CSVs, report.txt and plots")
    parser.add_argument("--route-col", default="route", help="route-dict column")
    parser.add_argument("--resolved-col", default="resolved", help="solvability-flag column")
    parser.add_argument("--sep", default=None,
                        help="CSV delimiter (default: sniff; use '\\t' for TSV)")
    parser.add_argument("--report", action="store_true",
                        help="write report.txt over all inputs (always printed to stdout)")
    parser.add_argument("--make-plots", action="store_true",
                        help="also save component and score PNGs (needs matplotlib)")
    return parser.parse_args()


def main() -> None:
    """Score every input CSV, write the scored copies, and report on the result."""
    args = parse_args()
    separator = args.sep.encode().decode("unicode_escape") if args.sep else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_file: List[pd.DataFrame] = []
    for input_path in args.input:
        frame = pd.read_csv(input_path, sep=separator, engine="python")
        for column in (args.route_col, args.resolved_col):
            if column not in frame.columns:
                raise SystemExit(
                    f"{input_path}: column '{column}' not found. Available: {list(frame.columns)}"
                )
        # Move any label already on the input aside so the report can compare old
        # with new and no stale column passes for a fresh one.
        frame = archive_previous_columns(frame)

        scored = score_dataframe(frame, args.route_col, args.resolved_col)
        scored_path = output_dir / f"{Path(input_path).stem}_scored.csv"
        scored.to_csv(scored_path, index=False)
        print(f"scored {len(scored):>6} rows from {input_path} -> {scored_path}")

        tagged = scored.copy()
        tagged["source"] = Path(input_path).name
        tagged.attrs = scored.attrs
        per_file.append(tagged)

    combined = pd.concat(per_file, ignore_index=True)
    combined.attrs = {
        key: sum(frame.attrs.get(key, 0) for frame in per_file)
        for key in ("n_no_target", "n_multi_root")
    }

    report = build_report(combined)
    print(f"\n{report}")

    if args.report:
        report_path = output_dir / "report.txt"
        report_path.write_text(f"inputs: {', '.join(args.input)}\n{report}", encoding="utf-8")
        print(f"report -> {report_path}")
    if args.make_plots:
        for path in save_plots(combined, output_dir):
            print(f"plot   -> {path}")


if __name__ == "__main__":
    main()
