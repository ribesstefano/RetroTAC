"""Compare two ways of keeping auxiliary reagents out of the balance term ``B``.

Companion to ``balance_examples.py``, which characterises ``B`` and sweeps
*size-based* cuts. This script answers the narrower definitional question that
sweep left open: **what counts as a coupling?**

``retro_scores/route_scores/route_tree_score.py`` defines

    S(D, B) = 1 / (D + 1 - B)

with ``B`` the harmonic mean of the ``min/max`` heavy-atom ratios over every
pair of reactants of every step holding 2+ reactants. Any molecule that reaches
a step's reactant list therefore enters ``B``, and a harmonic mean is dominated
by its smallest term.

.. note::

   **Pairwise definition, superseded on 3+ reactant steps.** This script pools
   one ratio per *pair* of reactants, which is what the scorer did when the
   analysis was written. The scorer now takes one ratio per step -- its largest
   reactant against the summed heavy atoms of all the others -- so the two agree
   on bimolecular steps (the vast majority) and differ wherever a step joins
   three or more fragments. The sweeps and conclusions below are kept as the
   record of that analysis; re-derive any number that depends on a high-arity
   step before quoting it against the current label.

Why some of those molecules should not be there
-----------------------------------------------
The planner resolves routes with AiZynthFinder's USPTO template library. Some
of those templates were extracted from records with faulty atom mapping, so an
auxiliary, solvent or reagent molecule is baked into the template as a mapped
reactant -- the thiohydantoin template that maps the product's carbonyl oxygen
onto DMF is the clearest case. A step like ``P => big_intermediate.CN(C)C=O``
is then read as a coupling of a 60-heavy-atom fragment with a 4-heavy-atom one,
contributing a ratio of 0.067 that pins the whole route's ``B``. Not every
multi-reactant step is an artefact: genuine multi-component reactions exist,
and formaldehyde, thiourea, hydrazine and azide are real reactants in
Mannich, thiazole, pyrazole and triazole chemistry. The decision of where to
draw the line is a chemistry judgement, not a statistic, so this script
measures the consequences of two candidate lines rather than picking one.

The two mechanisms
------------------
1. **A curated auxiliary blocklist** (:data:`AUXILIARY_SMILES`). A declared,
   commented list of reagent/solvent SMILES, canonicalised with RDKit and
   matched by canonical string. Derived from the reactant census of every step
   with more than two reactants over ``data/routes/routes.csv``; each entry
   carries that census count in its comment so the list can be audited against
   it. Overridable with ``--blocklist FILE``. Identity-based: it drops DMF
   wherever DMF appears, whatever the product is.
2. **A relative heavy-atom cut** (``--relative-cut``, default 0.10). A reactant
   counts as a fragment only when it carries at least that fraction of the
   *product's* heavy atoms. Size-based: it drops anything small relative to
   what is being made, named or not.

Both are also measured together (the union of what each removes), because they
fail in opposite directions:

- The relative cut **keeps auxiliaries on small products**. Triphosgene (12
  heavy atoms), CDI (12), Boc anhydride (15) and DPPA (17) clear a 10% cut
  whenever the product is an early-stage intermediate under ~120-170 heavy
  atoms, which is most of them. Section 4 counts those occurrences.
- The blocklist **misses auxiliaries nobody listed**. It is a closed set over
  an open problem: a template artefact involving a reagent outside the list
  passes through untouched. Section 5 counts what the relative cut removes
  that the blocklist does not.

A reactant is removed from the step's reactant list, not merely excluded from
pairs: the two are equivalent for the pairs that survive, but reactant-level
removal is what lets section 3 report how many 3+-reactant steps fall back to
2 or fewer once auxiliaries stop counting. That bears on the separate
``k(k-1)/2`` weighting issue -- a 3-reactant step contributes 3 ratios to the
pooled harmonic mean and a 4-reactant step 6, so high-arity steps are
over-weighted exactly where they are most likely to be artefacts.

What the measurement cannot change
----------------------------------
Removing a reactant changes ``B`` only. Depth is untouched, so every route stays
inside its own band ``(1/(D + 1), 1/D]``. The band divides 0.5 and 0.333 are
therefore crossing-proof by construction, up to routes sitting exactly on a
divide (a depth-2 route with ``B = 1`` scores exactly 0.5). Section 6 verifies
this empirically rather than asserting it: it is the reason the definitional
call can be made before retraining without relabelling anything, provided the
threshold is a band divide.

Usage (from the repo root; needs pandas, numpy, scipy and RDKit)::

    python scripts/score_analysis/auxiliary_filter_analysis.py
    python scripts/score_analysis/auxiliary_filter_analysis.py \\
        --relative-cut 0.15 --blocklist config/auxiliary_reagents.smi

The report goes to ``--output`` and to stdout. Nothing is written back to
``data/sets/``: this script only reads, and the shipped scorer's default
behaviour is unchanged.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import statistics
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
BALANCE_EXAMPLES_PATH = Path(__file__).resolve().parent / "balance_examples.py"

#: Curated auxiliary/reagent/solvent blocklist.
#:
#: ``(SMILES, note)``. The note carries the molecule's common name and its count
#: in the reactant census of every step with more than two reactants, so the
#: list can be checked against that census entry by entry. SMILES are
#: canonicalised with RDKit at load time, so the exact string written here does
#: not matter -- only the molecule.
#:
#: Scope: these are molecules that a correctly mapped template would carry as a
#: reagent, a solvent or a leaving group, not as one of the fragments being
#: joined. Entries that are *sometimes* genuine reactants are kept on the list
#: deliberately -- formaldehyde (Mannich, aminomethylation), thiourea (Hantzsch
#: thiazole), hydrazine (pyrazole, phthalimide cleavage), azide (Huisgen,
#: tetrazole), TMSCN (cyanation) and CDI (carbamate/urea formation) all appear
#: in real multi-component chemistry. Blocking them trades those cases away: the
#: balance term stops seeing a 4-heavy-atom reactant as half of a coupling,
#: which is right far more often than it is wrong in this dataset, but it is a
#: trade and not a free win.
AUXILIARY_SMILES: Tuple[Tuple[str, str], ...] = (
    ("O=C(n1ccnc1)n1ccnc1", "CDI, 1,1'-carbonyldiimidazole (census 228)"),
    ("C=O", "formaldehyde (census 156)"),
    ("Br", "hydrogen bromide (census 152)"),
    ("O=C(OC(Cl)(Cl)Cl)OC(Cl)(Cl)Cl", "triphosgene (census 130)"),
    ("CN(C)C=O", "DMF, dimethylformamide (census 96)"),
    ("Cl", "hydrogen chloride (census 64)"),
    ("O=C1CCC(=O)N1Br", "NBS, N-bromosuccinimide (census 59)"),
    ("CC(C)(C)O", "tert-butanol (census 48)"),
    ("[N-]=[N+]=NP(=O)(c1ccccc1)c1ccccc1", "DPPA, diphenylphosphoryl azide (census 47)"),
    ("C[Si](C)(C)C=[N+]=[N-]", "TMS-diazomethane (census 35)"),
    ("CO", "methanol (census 33)"),
    ("ClCCl", "dichloromethane (census 32)"),
    ("[N-]=[N+]=[N-]", "azide anion (census 31)"),
    ("CC(=O)N(C)C", "DMA, dimethylacetamide (census 26)"),
    ("O", "water (census 22)"),
    ("CCO", "ethanol (census 16)"),
    ("CC(C)(C)OC(=O)OC(=O)OC(C)(C)C", "Boc anhydride (census 16)"),
    ("COC(OC)N(C)C", "DMF-DMA, dimethylformamide dimethyl acetal (census 15)"),
    ("NC(N)=S", "thiourea (census 15)"),
    ("O=NO", "nitrous acid (census 15)"),
    ("C[Si](C)(C)C#N", "TMSCN, trimethylsilyl cyanide (census 14)"),
    ("NN", "hydrazine (census 11)"),
    ("O=S=O", "sulfur dioxide (census 9)"),
    ("B", "borane (census 8)"),
    ("O=S(=O)(O)O", "sulfuric acid (census 6)"),
    ("C#N", "hydrogen cyanide (census 5)"),
    ("N", "ammonia (census 4)"),
    ("NO", "hydroxylamine (census 3)"),
    ("CI", "iodomethane (census 2)"),
    ("F", "hydrogen fluoride (census 2)"),
    ("CC(=O)OC(C)=O", "acetic anhydride (census 1)"),
    ("O=[Se]=O", "selenium dioxide (census 1)"),
    ("O=[N+]([O-])O", "nitric acid (census 1)"),
    ("CN", "methylamine (census 1)"),
    ("O=C(O)C(F)(F)F", "TFA, trifluoroacetic acid (census 1)"),
)

#: Relative cuts swept in the sensitivity section, alongside ``--relative-cut``.
RELATIVE_SWEEP: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25)

#: The analytic band divides of ``S(D, B) = 1/(D + 1 - B)``: ``1/(D + 1)``
#: separates depth ``D`` from depth ``D + 1``. 0.5 is the D=1/D=2 divide and
#: 1/3 the D=2/D=3 divide. Reported with the paper's carried-over 0.7.
BAND_DIVIDES: Tuple[float, ...] = (0.5, 1.0 / 3.0)

#: Heavy-atom range of the auxiliaries that defeat a relative cut, per the
#: failure mode section 4 quantifies. Triphosgene is 12, CDI 12, Boc2O 15,
#: DPPA 17 -- all large enough to clear 10% of a mid-size product.
LARGE_AUXILIARY_MIN_HA = 10


def _load_module(path: Path, name: str) -> Any:
    """Import a module by file path, bypassing package ``__init__`` files.

    ``retro_scores.route_scores.__init__`` pulls in aizynthfinder, which is
    dropped project-wide, and ``scripts/`` is not a package at all. Loading by
    path gets the production code without either problem.

    Args:
        path: the ``.py`` file to load.
        name: the name to register it under in ``sys.modules``.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


be = _load_module(BALANCE_EXAMPLES_PATH, "balance_examples")
rts = be.rts

heavy_atoms = be.heavy_atoms
step_pairs = be.step_pairs
balance_from_pairs = be.balance_from_pairs
route_score = be.route_score


# ---------------------------------------------------------------------------
# Blocklist
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def canonical(smiles: str) -> str:
    """RDKit canonical SMILES of *smiles*, or the input unchanged if unparseable.

    Matching on canonical strings means the blocklist is a set of *molecules*,
    not of spellings, so ``OS(=O)(=O)O`` and ``O=S(=O)(O)O`` are one entry.

    Args:
        smiles: any SMILES string.

    Returns:
        The canonical SMILES, or *smiles* itself when RDKit cannot parse it (an
        unparseable reactant has 0 heavy atoms and never enters ``B`` anyway).
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else smiles


def build_blocklist(path: Optional[str] = None) -> Dict[str, str]:
    """Canonicalise the blocklist into a ``{canonical SMILES: note}`` mapping.

    Args:
        path: optional file of one entry per line, ``SMILES`` optionally
            followed by whitespace and a free-text note; ``#`` starts a comment
            line. ``None`` uses the committed :data:`AUXILIARY_SMILES`.

    Returns:
        Canonical SMILES to note. A duplicate molecule keeps its first note.

    Raises:
        SystemExit: when *path* holds no usable entry, so a typo'd file fails
            loudly instead of silently measuring an empty blocklist.
    """
    if path is None:
        entries = list(AUXILIARY_SMILES)
    else:
        entries = []
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            smiles, _, note = line.partition(" ")
            entries.append((smiles, note.strip() or "from --blocklist"))
        if not entries:
            raise SystemExit(f"no blocklist entries found in {path}")

    blocked: Dict[str, str] = {}
    for smiles, note in entries:
        blocked.setdefault(canonical(smiles), note)
    return blocked


# ---------------------------------------------------------------------------
# Filtering and re-scoring
# ---------------------------------------------------------------------------
def classify_reactant(
    smiles: str,
    product_ha: int,
    blocked: Optional[Dict[str, str]],
    relative: Optional[float],
) -> Tuple[bool, bool]:
    """Which mechanism(s) would remove this reactant from its step?

    Args:
        smiles: the reactant SMILES, already split on ``.``.
        product_ha: heavy-atom count of the step's product.
        blocked: canonical-SMILES blocklist, or None to disable that mechanism.
        relative: fraction-of-product threshold, or None to disable it.

    Returns:
        ``(by_blocklist, by_relative)``. Both may be true; a reactant is removed
        when either is.
    """
    by_blocklist = blocked is not None and canonical(smiles) in blocked
    by_relative = relative is not None and heavy_atoms(smiles) < relative * product_ha
    return by_blocklist, by_relative


def filter_step(
    product: str,
    reactants: Sequence[str],
    blocked: Optional[Dict[str, str]],
    relative: Optional[float],
) -> Tuple[List[str], List[str]]:
    """Split a step's reactants into those kept and those removed.

    Args:
        product: the step's product SMILES.
        reactants: its reactant SMILES.
        blocked: canonical-SMILES blocklist, or None.
        relative: fraction-of-product threshold, or None.

    Returns:
        ``(kept, removed)``, both in input order.
    """
    product_ha = heavy_atoms(product)
    kept: List[str] = []
    removed: List[str] = []
    for smiles in reactants:
        by_blocklist, by_relative = classify_reactant(
            smiles, product_ha, blocked, relative
        )
        (removed if (by_blocklist or by_relative) else kept).append(smiles)
    return kept, removed


def recompute_route(
    record: Dict[str, Any],
    blocked: Optional[Dict[str, str]] = None,
    relative: Optional[float] = None,
    aggregation: str = "harmonic_pooled",
) -> Dict[str, Any]:
    """Re-derive ``B`` and ``S`` for one route with auxiliaries removed.

    Depth is never recomputed: removing a reactant from a step cannot shorten
    the longest linear sequence, because the step itself stays. Only ``B`` and
    therefore ``S`` move.

    Args:
        record: one record from ``balance_examples.load_routes``.
        blocked: canonical-SMILES blocklist, or None.
        relative: fraction-of-product threshold, or None.
        aggregation: pooling passed through to
            ``balance_examples.balance_from_pairs``.

    Returns:
        ``balance`` (already defaulted to ``NEUTRAL_BALANCE`` on fallback),
        ``n_ratios``, ``fallback``, ``score``, ``n_removed`` (reactant
        occurrences removed), ``steps_touched``, and the arity transition counts
        ``arity3_to_small`` / ``arity3_to_pair`` / ``arity3_kept`` over this
        route's steps that started with 3+ reactants.
    """
    pairs: List[Dict[str, Any]] = []
    n_removed = 0
    steps_touched = 0
    arity3_to_small = 0
    arity3_to_pair = 0
    arity3_kept = 0

    for position, (product, reactants) in enumerate(record["tree"]["steps"]):
        # Unimolecular steps are left alone. Removing their single reactant
        # would change no ratio -- a 1-reactant step contributes none either
        # way -- but it would inflate the occurrence and step counts with
        # removals that have no effect on B, and make them disagree with the
        # per-molecule census in section 1.
        if len(reactants) < 2:
            continue
        kept, removed = filter_step(product, reactants, blocked, relative)
        if removed:
            n_removed += len(removed)
            steps_touched += 1
        if len(reactants) >= 3:
            if len(kept) <= 1:
                arity3_to_small += 1
            elif len(kept) == 2:
                arity3_to_pair += 1
            else:
                arity3_kept += 1
        for pair in step_pairs(product, kept):
            pair["step"] = position
            pairs.append(pair)

    balance, n_ratios = balance_from_pairs(pairs, aggregation)
    fallback = balance is None
    if fallback:
        balance = rts.NEUTRAL_BALANCE
    return {
        "balance": float(balance),
        "n_ratios": n_ratios,
        "fallback": fallback,
        "score": route_score(record["depth"], float(balance)),
        "n_removed": n_removed,
        "steps_touched": steps_touched,
        "arity3_to_small": arity3_to_small,
        "arity3_to_pair": arity3_to_pair,
        "arity3_kept": arity3_kept,
    }


MECHANISMS: Tuple[str, ...] = ("none", "blocklist", "relative", "both")


def mechanism_kwargs(
    mechanism: str, blocked: Dict[str, str], relative: float
) -> Dict[str, Any]:
    """Translate a mechanism name into ``recompute_route`` keyword arguments.

    Args:
        mechanism: one of :data:`MECHANISMS`.
        blocked: the loaded blocklist.
        relative: the relative-cut fraction.

    Returns:
        Keyword arguments selecting that mechanism.

    Raises:
        ValueError: on an unknown mechanism name.
    """
    if mechanism == "none":
        return {}
    if mechanism == "blocklist":
        return {"blocked": blocked}
    if mechanism == "relative":
        return {"relative": relative}
    if mechanism == "both":
        return {"blocked": blocked, "relative": relative}
    raise ValueError(f"unknown mechanism '{mechanism}'")


def measure(
    records: List[Dict[str, Any]],
    label: str,
    threshold: float,
    **cut: Any,
) -> Dict[str, Any]:
    """Re-score every route under one filter and summarise the effect.

    Args:
        records: the solved routes.
        label: the row label for the report table.
        threshold: the carried-over classification boundary, for ``flips``.
        **cut: ``blocked`` and/or ``relative``, as from :func:`mechanism_kwargs`.

    Returns:
        One row of summary statistics. ``cross_0.500`` and ``cross_0.333`` count
        routes changing side of a band divide; ``rho_B`` is Spearman against the
        shipped ``B`` and ``rho_S`` against the shipped ``S`` -- never read one
        as the other, since ``S`` is lexicographic in ``(D, B)`` and depth pins
        most of its ranking.
    """
    shipped_balance = np.array([record["balance"] for record in records])
    shipped_score = np.array([record["score"] for record in records])

    results = [recompute_route(record, **cut) for record in records]
    balance = np.array([result["balance"] for result in results])
    score = np.array([result["score"] for result in results])

    row: Dict[str, Any] = {
        "filter": label,
        "occ_removed": int(sum(result["n_removed"] for result in results)),
        "steps_hit": int(sum(result["steps_touched"] for result in results)),
        "routes_hit": int(sum(1 for result in results if result["n_removed"])),
        "mean_B": float(balance.mean()),
        "median_B": float(np.median(balance)),
        "mean_S": float(score.mean()),
        "median_S": float(np.median(score)),
        "max_abs_dS": float(np.abs(score - shipped_score).max()),
        "n_fallback": int(sum(result["fallback"] for result in results)),
        "rho_B": float(spearmanr(shipped_balance, balance).statistic),
        "rho_S": float(spearmanr(shipped_score, score).statistic),
        "flips": int(
            ((score >= threshold) != (shipped_score >= threshold)).sum()
        ),
    }
    for divide in BAND_DIVIDES:
        row[f"cross_{divide:.3f}"] = int(
            ((score >= divide) != (shipped_score >= divide)).sum()
        )
    row["_results"] = results
    return row


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------
def _fmt(frame: pd.DataFrame) -> str:
    """Render a table without the index, four decimals on floats."""
    return frame.to_string(index=False, float_format=lambda value: f"{value:.4f}")


def section_header(
    args: argparse.Namespace,
    records: List[Dict[str, Any]],
    blocked: Dict[str, str],
) -> List[str]:
    """Inputs, route counts and the blocklist as actually loaded."""
    depths = collections.Counter(record["depth"] for record in records)
    lines = [
        "=" * 78,
        "AUXILIARY-REAGENT FILTERS FOR THE BALANCE TERM B",
        "=" * 78,
        "",
        f"inputs           : {', '.join(args.input)}",
        f"solved routes    : {len(records)}",
        f"depth histogram  : "
        + ", ".join(f"D={depth}:{count}" for depth, count in sorted(depths.items())),
        f"relative cut     : {args.relative_cut:.0%} of the product's heavy atoms",
        f"blocklist        : {len(blocked)} molecules"
        + (f" from {args.blocklist}" if args.blocklist else " (committed default)"),
        f"paper threshold  : {args.threshold} (carried over, not calibrated)",
        f"band divides     : "
        + ", ".join(f"{divide:.3f}" for divide in BAND_DIVIDES),
        "",
        "Nothing here is written back to data/sets/ and the shipped scorer is "
        "unchanged: this",
        "is a measurement of two candidate definitions of 'coupling', not a "
        "relabelling.",
        "",
    ]
    return lines


def section_blocklist_census(
    records: List[Dict[str, Any]], blocked: Dict[str, str], args: argparse.Namespace
) -> List[str]:
    """Per-molecule census of the blocklist, as it occurs in these routes.

    The counts here are over the committed splits and over *every* arity, so
    they are larger than the 3+-reactant census quoted in each entry's note.
    Both numbers matter: the note's census is what the list was derived from,
    these counts are what the list would actually remove.
    """
    lines = [
        "=" * 78,
        "1. BLOCKLIST CENSUS OVER THE SPLITS",
        "=" * 78,
        "",
        "occurrences of each listed molecule as a reactant of a 2+-reactant "
        "step, split by the",
        "step's arity. 'arity2' steps become unimolecular when the auxiliary "
        "goes, so they stop",
        "contributing to B entirely; 'arity3+' steps usually keep contributing "
        "with fewer pairs.",
        "The note's census count comes from the 3+-reactant reactant census the "
        "list was derived",
        "from, over data/routes/routes.csv -- a different population from these "
        "splits, so the",
        "numbers are related but not equal.",
        "",
    ]

    per_molecule: Dict[str, Dict[str, Any]] = {
        key: {
            "smiles": key,
            "HA": heavy_atoms(key),
            "note": note,
            "arity2": 0,
            "arity3+": 0,
            "routes": set(),
        }
        for key, note in blocked.items()
    }

    for record in records:
        for product, reactants in record["tree"]["steps"]:
            if len(reactants) < 2:
                continue
            bucket = "arity2" if len(reactants) == 2 else "arity3+"
            for smiles in reactants:
                key = canonical(smiles)
                if key in per_molecule:
                    per_molecule[key][bucket] += 1
                    per_molecule[key]["routes"].add(
                        (record["source"], record["row"])
                    )

    rows = []
    for entry in per_molecule.values():
        total = entry["arity2"] + entry["arity3+"]
        rows.append(
            {
                "smiles": entry["smiles"],
                "HA": entry["HA"],
                "arity2": entry["arity2"],
                "arity3+": entry["arity3+"],
                "total": total,
                "routes": len(entry["routes"]),
                "note": entry["note"],
            }
        )
    frame = pd.DataFrame(rows).sort_values("total", ascending=False)
    lines.append(_fmt(frame))
    lines.append("")
    lines.append(
        f"  total occurrences removed by the blocklist: {int(frame['total'].sum())} "
        f"({int(frame['arity2'].sum())} in 2-reactant steps, "
        f"{int(frame['arity3+'].sum())} in 3+-reactant steps)"
    )
    unseen = frame[frame["total"] == 0]
    if not unseen.empty:
        lines.append(
            f"  {len(unseen)} listed molecules never appear in these splits: "
            + ", ".join(unseen["smiles"].tolist())
        )
    lines.append("")
    return lines


def section_mechanisms(
    records: List[Dict[str, Any]], blocked: Dict[str, str], args: argparse.Namespace
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """The head-to-head table: each mechanism and both together.

    Returns:
        The report lines and the per-mechanism measurement rows, so later
        sections can reuse the re-scored results without recomputing them.
    """
    lines = [
        "=" * 78,
        "2. MECHANISM COMPARISON",
        "=" * 78,
        "",
        "'none' is the shipped scorer, for reference. Each other row removes "
        "reactants from their",
        "steps, re-pairs what remains, re-aggregates B and re-scores at the "
        "route's own depth.",
        "",
    ]

    measurements: Dict[str, Dict[str, Any]] = {}
    for mechanism in MECHANISMS:
        label = {
            "none": "none (shipped)",
            "blocklist": "blocklist",
            "relative": f"relative {args.relative_cut:.0%}",
            "both": f"blocklist + {args.relative_cut:.0%}",
        }[mechanism]
        measurements[mechanism] = measure(
            records,
            label,
            args.threshold,
            **mechanism_kwargs(mechanism, blocked, args.relative_cut),
        )

    display = pd.DataFrame(
        [
            {key: value for key, value in row.items() if not key.startswith("_")}
            for row in measurements.values()
        ]
    )
    lines.append(_fmt(display))
    lines.append("")
    lines.append(
        "  occ_removed  reactant occurrences removed across all steps of all routes"
    )
    lines.append("  steps_hit    steps losing at least one reactant")
    lines.append("  routes_hit   routes with at least one such step")
    lines.append(
        "  n_fallback   routes left with no ratio at all, which take "
        f"NEUTRAL_BALANCE = {rts.NEUTRAL_BALANCE}"
    )
    lines.append(
        "  rho_B / rho_S  Spearman against the shipped B and the shipped S. "
        "These are NOT"
    )
    lines.append(
        "               interchangeable: S is lexicographic in (D, B), so depth "
        "pins most of"
    )
    lines.append(
        "               its ranking and a large change in B shows up as a small "
        "change in S."
    )
    lines.append(
        f"  flips        routes changing side of the carried-over "
        f"{args.threshold} boundary"
    )
    lines.append(
        "  cross_*      routes changing side of a band divide (see section 6)"
    )
    lines.append("")
    return lines, measurements


def section_arity_collapse(
    measurements: Dict[str, Dict[str, Any]], args: argparse.Namespace
) -> List[str]:
    """How many 3+-reactant steps stop being 3+ once auxiliaries are removed.

    Pooled-harmonic ``B`` weights a step by ``k(k - 1)/2``, so a 3-reactant step
    counts three times and a 4-reactant step six. If most high-arity steps are
    auxiliary artefacts, that weighting is amplifying exactly the wrong steps,
    and the collapse counts here say how much of it the filters remove.
    """
    lines = [
        "=" * 78,
        "3. ARITY COLLAPSE OF 3+-REACTANT STEPS",
        "=" * 78,
        "",
        "Bears on the separate k(k-1)/2 weighting issue: a step with k reactants "
        "contributes",
        "k(k-1)/2 ratios to the pooled harmonic mean, so 3-reactant steps count "
        "three times and",
        "4-reactant steps six. Rows count steps that started with 3 or more "
        "reactants.",
        "",
    ]

    baseline = measurements["none"]["_results"]
    total_3plus = sum(
        result["arity3_to_small"] + result["arity3_to_pair"] + result["arity3_kept"]
        for result in baseline
    )

    rows = []
    for mechanism in MECHANISMS:
        results = measurements[mechanism]["_results"]
        to_small = sum(result["arity3_to_small"] for result in results)
        to_pair = sum(result["arity3_to_pair"] for result in results)
        kept = sum(result["arity3_kept"] for result in results)
        rows.append(
            {
                "filter": measurements[mechanism]["filter"],
                "3+ steps": to_small + to_pair + kept,
                "-> <=1 reactant": to_small,
                "-> exactly 2": to_pair,
                "-> still 3+": kept,
                "collapsed %": (
                    100.0 * (to_small + to_pair) / total_3plus if total_3plus else 0.0
                ),
            }
        )
    lines.append(_fmt(pd.DataFrame(rows)))
    lines.append("")
    lines.append(
        "  '-> <=1 reactant' steps contribute no ratio at all afterwards: they "
        "were a single"
    )
    lines.append(
        "  fragment plus reagents, i.e. a functional-group transformation, not a "
        "coupling."
    )
    lines.append(
        "  '-> exactly 2' steps keep one ratio instead of three or six, which is "
        "the weighting"
    )
    lines.append("  fix the k(k-1)/2 issue asks for.")
    lines.append("")
    return lines


def section_large_auxiliaries(
    records: List[Dict[str, Any]], blocked: Dict[str, str], args: argparse.Namespace
) -> List[str]:
    """Auxiliaries big enough to clear the relative cut: the case for both.

    A relative cut asks "is this reactant a meaningful share of the product?".
    An auxiliary of 12 to 17 heavy atoms on an early-stage intermediate of 40
    answers yes, so the cut keeps it and the artefact survives.
    """
    lines = [
        "=" * 78,
        "4. AUXILIARIES THAT DEFEAT THE RELATIVE CUT",
        "=" * 78,
        "",
        f"Occurrences of a blocklisted molecule that a {args.relative_cut:.0%} "
        "relative cut would KEEP,",
        "because the product is small enough that the auxiliary clears the "
        "threshold. These are",
        "the occurrences only the blocklist can remove -- the argument for using "
        "both mechanisms",
        "rather than the size cut alone.",
        "",
    ]

    survivors: Dict[str, Dict[str, Any]] = collections.defaultdict(
        lambda: {"kept": 0, "removed": 0, "product_ha": []}
    )
    for record in records:
        for product, reactants in record["tree"]["steps"]:
            if len(reactants) < 2:
                continue
            product_ha = heavy_atoms(product)
            for smiles in reactants:
                key = canonical(smiles)
                if key not in blocked:
                    continue
                reactant_ha = heavy_atoms(smiles)
                entry = survivors[key]
                if reactant_ha >= args.relative_cut * product_ha:
                    entry["kept"] += 1
                    entry["product_ha"].append(product_ha)
                else:
                    entry["removed"] += 1

    rows = []
    for key, entry in survivors.items():
        if not entry["kept"]:
            continue
        products = entry["product_ha"]
        rows.append(
            {
                "smiles": key,
                "HA": heavy_atoms(key),
                "kept by cut": entry["kept"],
                "removed by cut": entry["removed"],
                "min P HA": min(products),
                "median P HA": float(statistics.median(products)),
                "max P HA": max(products),
                "note": blocked[key],
            }
        )
    if not rows:
        lines.append(
            f"  no blocklisted occurrence clears the {args.relative_cut:.0%} cut: "
            "on this data the"
        )
        lines.append("  size cut alone would remove all of them.")
        lines.append("")
        return lines

    frame = pd.DataFrame(rows).sort_values("kept by cut", ascending=False)
    lines.append(_fmt(frame))
    lines.append("")
    total_kept = int(frame["kept by cut"].sum())
    large = frame[frame["HA"] >= LARGE_AUXILIARY_MIN_HA]
    lines.append(
        f"  {total_kept} auxiliary occurrences survive the "
        f"{args.relative_cut:.0%} relative cut; "
        f"{int(large['kept by cut'].sum())} of them are molecules of "
        f">= {LARGE_AUXILIARY_MIN_HA} heavy atoms"
    )
    lines.append(
        f"  ({', '.join(large['smiles'].tolist()) or 'none'}), which is the "
        "failure mode that"
    )
    lines.append(
        "  motivates the blocklist: a 12-to-17-heavy-atom reagent is simply not "
        "small relative to"
    )
    lines.append("  a mid-size intermediate, however clearly it is a reagent.")
    lines.append("")
    lines.append("  P HA columns describe the products those surviving occurrences sit on.")
    lines.append("")
    return lines


def section_relative_overreach(
    records: List[Dict[str, Any]], blocked: Dict[str, str], args: argparse.Namespace
) -> List[str]:
    """What the relative cut removes that the blocklist does not: the converse.

    A reactant the planner itself ordered as a building block is a reactant by
    the planner's own account. The relative cut removing such a molecule is not
    automatically wrong -- a genuine small building block still makes ``B``
    report a lopsided coupling -- but it is a different decision from removing a
    mapping artefact, and the count says how often the cut makes it.
    """
    lines = [
        "=" * 78,
        "5. WHAT THE RELATIVE CUT REMOVES THAT THE BLOCKLIST DOES NOT",
        "=" * 78,
        "",
        "The mirror of section 4. A blocklist is a closed set over an open "
        "problem, so the",
        "relative cut is what catches reagents nobody listed. The split below "
        "says how much of",
        "its removal is unlisted molecules, and how many of those the planner "
        "itself ordered as",
        "building blocks (present in the route's own buildingBlocks list), which "
        "means the",
        "planner meant them as reactants rather than as template residue.",
        "",
    ]

    unlisted: Dict[str, Dict[str, Any]] = collections.defaultdict(
        lambda: {"occurrences": 0, "in_bb": 0}
    )
    listed_removed = 0
    for record in records:
        building_blocks = {canonical(smiles) for smiles in record["building_blocks"]}
        for product, reactants in record["tree"]["steps"]:
            if len(reactants) < 2:
                continue
            product_ha = heavy_atoms(product)
            for smiles in reactants:
                _, by_relative = classify_reactant(
                    smiles, product_ha, blocked, args.relative_cut
                )
                if not by_relative:
                    continue
                key = canonical(smiles)
                if key in blocked:
                    listed_removed += 1
                    continue
                entry = unlisted[key]
                entry["occurrences"] += 1
                entry["in_bb"] += int(key in building_blocks)

    total_unlisted = sum(entry["occurrences"] for entry in unlisted.values())
    total_in_bb = sum(entry["in_bb"] for entry in unlisted.values())
    lines.append(
        f"  removed by the {args.relative_cut:.0%} cut and on the blocklist   : "
        f"{listed_removed}"
    )
    lines.append(
        f"  removed by the {args.relative_cut:.0%} cut and NOT on the blocklist: "
        f"{total_unlisted} occurrences, {len(unlisted)} molecules"
    )
    lines.append(
        f"  of those, in the route's own buildingBlocks               : "
        f"{total_in_bb}"
        + (
            f" ({100.0 * total_in_bb / total_unlisted:.1f}%)"
            if total_unlisted
            else ""
        )
    )
    lines.append("")

    rows = [
        {
            "smiles": key,
            "HA": heavy_atoms(key),
            "occurrences": entry["occurrences"],
            "in buildingBlocks": entry["in_bb"],
            "formula": be._formula(key),
        }
        for key, entry in unlisted.items()
    ]
    if rows:
        frame = (
            pd.DataFrame(rows)
            .sort_values("occurrences", ascending=False)
            .head(args.top)
        )
        lines.append(f"top {len(frame)} unlisted molecules the cut removes")
        lines.append("-" * 78)
        lines.append(_fmt(frame))
        lines.append("")
    return lines


def section_bands(
    records: List[Dict[str, Any]],
    measurements: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
) -> List[str]:
    """Why no filter on ``B`` can relabel a band-divide threshold.

    ``S`` lives in ``(1/(D + 1), 1/D]`` and the filters never touch ``D``, so a
    route cannot leave its band. A route can only change side of a divide by
    sitting exactly on it -- depth ``D`` with ``B = 1`` scores exactly ``1/D``
    -- and then losing that perfect balance. The counts verify it rather than
    taking it on trust.
    """
    lines = [
        "=" * 78,
        "6. BAND DIVIDES AND WHAT CAN BE RELABELLED",
        "=" * 78,
        "",
        "S(D, B) = 1/(D + 1 - B) with B in (0, 1] puts every route in "
        "(1/(D+1), 1/D]. None of",
        "these filters changes D -- removing a reactant leaves the step, and the "
        "step is what the",
        "depth is counted over -- so no route can leave its band. A band-divide "
        "threshold is",
        "therefore unflippable except at the boundary itself: a depth-D route "
        "with B = 1 scores",
        "exactly 1/D and can drop below it.",
        "",
    ]

    rows = []
    for mechanism in MECHANISMS:
        row = measurements[mechanism]
        entry = {"filter": row["filter"], f"flips at {args.threshold}": row["flips"]}
        for divide in BAND_DIVIDES:
            entry[f"cross {divide:.3f}"] = row[f"cross_{divide:.3f}"]
        rows.append(entry)
    lines.append(_fmt(pd.DataFrame(rows)))
    lines.append("")

    # Name every route that changes side of any of the three thresholds, so the
    # counts above can be checked one by one instead of taken on trust. 0.7 is
    # not a band divide -- the depth-1 band is (0.5, 1] and straddles it -- so a
    # depth-1 route crossing 0.7 is expected, while a crossing at 0.5 or 0.333
    # can only be a route that reaches its band ceiling exactly.
    lines.append("every route that changes side of a threshold, with its depth")
    lines.append("-" * 78)
    crossing_rows = []
    for mechanism in MECHANISMS[1:]:
        results = measurements[mechanism]["_results"]
        for index, record in enumerate(records):
            new_score = results[index]["score"]
            for threshold in (args.threshold, *BAND_DIVIDES):
                if (new_score >= threshold) == (record["score"] >= threshold):
                    continue
                crossing_rows.append(
                    {
                        "filter": measurements[mechanism]["filter"],
                        "threshold": threshold,
                        "route": f"{record['source']} row {record['row']}",
                        "D": record["depth"],
                        "B_old": record["balance"],
                        "B_new": results[index]["balance"],
                        "S_old": record["score"],
                        "S_new": new_score,
                    }
                )
    if crossing_rows:
        lines.append(_fmt(pd.DataFrame(crossing_rows)))
    else:
        lines.append("  none, under any of the filters")
    lines.append("")

    at_boundary = collections.Counter(
        record["depth"] for record in records if record["balance"] >= 1.0 - 1e-12
    )
    lines.append(
        "  routes sitting exactly on their band ceiling (B = 1, S = 1/D), the "
        "only ones a"
    )
    lines.append(
        "    B-only change could move across a divide: "
        + (
            ", ".join(f"D={depth}:{count}" for depth, count in sorted(at_boundary.items()))
            or "none"
        )
    )
    lines.append("")

    # Within-band rank churn is the real cost: at fixed D, S is strictly
    # increasing in B, so Spearman(S_new, S_old) inside a band is exactly
    # Spearman(B_new, B_old) there. That is what a filter actually changes.
    lines.append("within-band rank churn (Spearman of the new ordering against the shipped one)")
    lines.append("-" * 78)
    depths = sorted({record["depth"] for record in records})
    churn_rows = []
    for mechanism in MECHANISMS[1:]:
        results = measurements[mechanism]["_results"]
        entry: Dict[str, Any] = {"filter": measurements[mechanism]["filter"]}
        for depth in depths:
            index = [i for i, record in enumerate(records) if record["depth"] == depth]
            if len(index) < 3:
                entry[f"D={depth}"] = float("nan")
                continue
            old = np.array([records[i]["balance"] for i in index])
            new = np.array([results[i]["balance"] for i in index])
            if np.ptp(old) == 0 or np.ptp(new) == 0:
                entry[f"D={depth}"] = float("nan")
                continue
            entry[f"D={depth}"] = float(spearmanr(old, new).statistic)
        churn_rows.append(entry)
    lines.append(_fmt(pd.DataFrame(churn_rows)))
    lines.append("")
    lines.append(
        "  n per band: "
        + ", ".join(
            f"D={depth}:{sum(1 for record in records if record['depth'] == depth)}"
            for depth in depths
        )
    )
    lines.append(
        "  This is the whole effect of the definitional change on the label: a "
        "reordering inside"
    )
    lines.append(
        "  each depth band, with the bands themselves fixed. Low numbers here "
        "mean the filter"
    )
    lines.append("  rewrites the tiebreaker; they do not mean the label is broken.")
    lines.append("")
    return lines


def section_sensitivity(
    records: List[Dict[str, Any]], blocked: Dict[str, str], args: argparse.Namespace
) -> List[str]:
    """Sweep the relative cut, with and without the blocklist underneath it."""
    lines = [
        "=" * 78,
        "7. RELATIVE-CUT SENSITIVITY, WITH AND WITHOUT THE BLOCKLIST",
        "=" * 78,
        "",
        "How much of the effect is the cut's exact value, and how much is "
        "already taken by the",
        "blocklist. A flat column means the choice of X is not load-bearing "
        "once the named",
        "auxiliaries are gone.",
        "",
    ]
    cuts = sorted(set(RELATIVE_SWEEP) | {args.relative_cut})

    rows = []
    for cut in cuts:
        for with_blocklist in (False, True):
            kwargs: Dict[str, Any] = {}
            if cut > 0:
                kwargs["relative"] = cut
            if with_blocklist:
                kwargs["blocked"] = blocked
            row = measure(
                records,
                f"{cut:.0%}" + (" + blocklist" if with_blocklist else ""),
                args.threshold,
                **kwargs,
            )
            rows.append(
                {key: value for key, value in row.items() if not key.startswith("_")}
            )
    lines.append(_fmt(pd.DataFrame(rows)))
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare a curated auxiliary blocklist against a relative "
            "heavy-atom cut as definitions of a coupling for the balance term B."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        default=list(be.DEFAULT_INPUTS),
        help="routes CSVs (default: both files under data/sets/)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="outputs/route_score_analysis/auxiliary_filter_analysis.txt",
        help="where to write the report (also printed to stdout)",
    )
    parser.add_argument(
        "--blocklist",
        default=None,
        help=(
            "file of auxiliary SMILES, one per line with an optional note after "
            "a space and '#' for comments (default: the committed "
            "AUXILIARY_SMILES list)"
        ),
    )
    parser.add_argument(
        "--relative-cut",
        type=float,
        default=0.10,
        help=(
            "a reactant counts as a fragment only at or above this fraction of "
            "the product's heavy atoms (default 0.10)"
        ),
    )
    parser.add_argument(
        "--top",
        type=int,
        default=30,
        help="how many molecules to list in the per-molecule tables (default 30)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=rts.CLASSIFICATION_THRESHOLD,
        help=(
            "carried-over label boundary for the flip counts (default "
            f"{rts.CLASSIFICATION_THRESHOLD}; see section 6 for why the band "
            "divides are the principled alternatives)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Load the routes, build the report, write it and print it."""
    args = parse_args(argv)
    blocked = build_blocklist(args.blocklist)
    records = be.load_routes(args.input)
    if not records:
        raise SystemExit("no solved routes in the inputs; nothing to analyse")

    lines: List[str] = []
    lines += section_header(args, records, blocked)
    lines += section_blocklist_census(records, blocked, args)
    mechanism_lines, measurements = section_mechanisms(records, blocked, args)
    lines += mechanism_lines
    lines += section_arity_collapse(measurements, args)
    lines += section_large_auxiliaries(records, blocked, args)
    lines += section_relative_overreach(records, blocked, args)
    lines += section_bands(records, measurements, args)
    lines += section_sensitivity(records, blocked, args)
    report = "\n".join(lines)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nwrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
