"""Tests for ``scripts/score_analysis/auxiliary_filter_analysis.py``.

Covers the logic that script owns; the ratio and aggregation machinery it
borrows from ``balance_examples.py`` is pinned by ``test_balance_examples.py``
and the scorer itself by ``test_route_tree_score.py``.

* the blocklist: RDKit canonicalisation, so an entry is a molecule and not a
  spelling, and :func:`build_blocklist`'s file form;
* :func:`classify_reactant` and :func:`filter_step`, the two mechanisms, on
  their own and together, including the boundary of the relative cut (a
  reactant is removed **strictly below** the fraction, so a reactant at exactly
  10% of the product survives);
* :func:`recompute_route`: that with no filter it reproduces the **pairwise**
  balance the script still aggregates (which, since the scorer moved to one
  largest-vs-summed-rest ratio per step, is no longer the shipped ``B`` on steps
  with 3+ reactants), that removal is reactant-level, that it leaves depth
  alone, that a 2-reactant step losing one reactant stops contributing a ratio
  at all, and the arity-collapse counters section 3 of the report is built from;
* :func:`measure`: the invariant the report's band section rests on -- because
  depth never changes, no filter on ``B`` can move a route across a band
  divide, so ``cross_*`` is zero except for routes sitting exactly on a divide.

Heavy-atom counts are injected by monkeypatching, so the arithmetic is exact.
The blocklist tests use real RDKit, which the project hard-requires.

Run with the repo's pytest configuration::

    pytest tests/test_auxiliary_filter_analysis.py
"""
from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = (
    REPO_ROOT / "scripts" / "score_analysis" / "auxiliary_filter_analysis.py"
)


def _load_script():
    """Import the analysis script by path; it is not an installed module."""
    spec = importlib.util.spec_from_file_location(
        "auxiliary_filter_analysis", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["auxiliary_filter_analysis"] = module
    spec.loader.exec_module(module)
    return module


afa = _load_script()
be = afa.be
rts = afa.rts

#: ``T => BIG.AUX`` is a reagent step (one fragment plus an auxiliary),
#: ``BIG => HALF_A.HALF_B.AUX`` a balanced coupling carrying the same auxiliary
#: as template residue. The second step is what exercises the arity collapse.
SYNTHETIC_ROUTE = {
    1: [["T => BIG.AUX", ""]],
    2: [["BIG => HALF_A.HALF_B.AUX", ""]],
}

#: Heavy-atom counts for the synthetic route. AUX has 5, so it is 5/80 = 6.25%
#: of T and 5/60 = 8.3% of BIG: below a 10% relative cut on both.
COUNTS = {"T": 80, "BIG": 60, "AUX": 5, "HALF_A": 30, "HALF_B": 30}


@pytest.fixture
def counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace heavy-atom counting with :data:`COUNTS` everywhere it is used.

    Both modules bind ``heavy_atoms`` at import, and ``balance_examples``'s
    ``step_pairs`` reads its own module global, so all three names need the
    substitute for the arithmetic to be exact.
    """

    def fake_heavy_atoms(smiles: str) -> int:
        return COUNTS.get(smiles, 0)

    monkeypatch.setattr(afa, "heavy_atoms", fake_heavy_atoms)
    monkeypatch.setattr(be, "heavy_atoms", fake_heavy_atoms)
    monkeypatch.setattr(rts, "heavy_atoms", fake_heavy_atoms)


@pytest.fixture
def record(counts: None) -> Dict[str, Any]:
    """One record in the shape ``balance_examples.load_routes`` produces."""
    tree = be.parse_route(SYNTHETIC_ROUTE)
    result = rts.score_route(True, SYNTHETIC_ROUTE)
    return {
        "source": "synthetic",
        "row": 0,
        "smiles": "T",
        "tree": tree,
        "pairs": be.route_pairs(tree),
        "depth": int(result["depth"]),
        "balance": float(result["balance"]),
        "score": float(result["synthesizability"]),
        "n_steps": int(result["n_steps"]),
        "n_BB": int(result["n_BB"]),
        "fallback": bool(result["balance_fallback"]),
        "building_blocks": ["HALF_A", "HALF_B", "AUX"],
    }


# ---------------------------------------------------------------------------
# Blocklist
# ---------------------------------------------------------------------------
def test_blocklist_entries_all_parse() -> None:
    """Every committed entry is a SMILES RDKit can read."""
    from rdkit import Chem

    for smiles, note in afa.AUXILIARY_SMILES:
        assert Chem.MolFromSmiles(smiles) is not None, f"{smiles} ({note})"


def test_blocklist_has_no_duplicate_molecules() -> None:
    """Two spellings of one molecule would silently shrink the list."""
    canonical = [afa.canonical(smiles) for smiles, _note in afa.AUXILIARY_SMILES]
    assert len(canonical) == len(set(canonical))
    assert len(afa.build_blocklist()) == len(afa.AUXILIARY_SMILES)


def test_blocklist_matches_on_molecule_not_spelling() -> None:
    """A non-canonical spelling of a listed molecule still matches."""
    blocked = afa.build_blocklist()
    # Sulfuric acid is committed as O=S(=O)(O)O; this is the same molecule.
    assert afa.canonical("OS(=O)(=O)O") in blocked
    # Water, ammonia, HCl and HBr are the one-atom entries that must survive
    # canonicalisation unchanged, since they are what the census is full of.
    for smiles in ("O", "N", "Cl", "Br"):
        assert afa.canonical(smiles) in blocked


def test_canonical_passes_through_unparseable_smiles() -> None:
    """An unparseable token comes back unchanged rather than raising."""
    assert afa.canonical("BIG") == "BIG"


def test_build_blocklist_reads_a_file(tmp_path: Path) -> None:
    """The file form takes one SMILES per line, with comments and notes."""
    path = tmp_path / "aux.smi"
    path.write_text(
        "# a comment line\n"
        "\n"
        "OS(=O)(=O)O  sulfuric acid, spelled differently\n"
        "O water\n",
        encoding="utf-8",
    )
    blocked = afa.build_blocklist(str(path))
    assert set(blocked) == {afa.canonical("O=S(=O)(O)O"), afa.canonical("O")}
    assert blocked[afa.canonical("O")] == "water"


def test_build_blocklist_rejects_an_empty_file(tmp_path: Path) -> None:
    """An all-comment file is a typo, not an empty blocklist."""
    path = tmp_path / "aux.smi"
    path.write_text("# nothing here\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        afa.build_blocklist(str(path))


# ---------------------------------------------------------------------------
# The two mechanisms
# ---------------------------------------------------------------------------
def test_classify_reactant_reports_each_mechanism(counts: None) -> None:
    """Both criteria are reported separately, and both can fire at once."""
    blocked = {"AUX": "the auxiliary"}
    assert afa.classify_reactant("AUX", COUNTS["T"], blocked, None) == (True, False)
    assert afa.classify_reactant("AUX", COUNTS["T"], None, 0.10) == (False, True)
    assert afa.classify_reactant("AUX", COUNTS["T"], blocked, 0.10) == (True, True)
    assert afa.classify_reactant("HALF_A", COUNTS["BIG"], blocked, 0.10) == (
        False,
        False,
    )


def test_relative_cut_is_strict_at_the_boundary(counts: None) -> None:
    """A reactant at exactly the fraction survives; just below it does not."""
    # AUX is 5 heavy atoms; at a 10% cut the boundary product is 50 atoms.
    assert afa.classify_reactant("AUX", 50, None, 0.10) == (False, False)
    assert afa.classify_reactant("AUX", 51, None, 0.10) == (False, True)


def test_filter_step_removes_by_either_mechanism(counts: None) -> None:
    """Removal is reactant-level and order-preserving."""
    blocked = {"AUX": "the auxiliary"}
    kept, removed = afa.filter_step(
        "BIG", ["HALF_A", "HALF_B", "AUX"], blocked, None
    )
    assert kept == ["HALF_A", "HALF_B"]
    assert removed == ["AUX"]

    kept, removed = afa.filter_step("BIG", ["HALF_A", "HALF_B", "AUX"], None, None)
    assert kept == ["HALF_A", "HALF_B", "AUX"]
    assert removed == []


# ---------------------------------------------------------------------------
# Re-scoring one route
# ---------------------------------------------------------------------------
def test_recompute_route_with_no_filter_matches_the_pairwise_balance(
    record: Dict[str, Any]
) -> None:
    """With no filter, the route scores as the *pairwise* aggregation says.

    ``T => BIG.AUX`` gives 5/60; ``BIG => HALF_A.HALF_B.AUX`` gives 30/30, 5/30
    and 5/30. This script pools those four ratios. That was the shipped ``B``
    until the scorer moved to one largest-vs-summed-rest ratio per step, so on
    the 3-reactant step the two now differ -- see
    :func:`test_shipped_balance_differs_on_the_three_reactant_step`.
    """
    result = afa.recompute_route(record)
    expected = statistics.harmonic_mean([5 / 60, 1.0, 5 / 30, 5 / 30])
    assert result["balance"] == pytest.approx(expected)
    assert result["score"] == pytest.approx(be.route_score(2, expected))
    assert result["n_removed"] == 0
    assert result["steps_touched"] == 0


def test_shipped_balance_differs_on_the_three_reactant_step(
    record: Dict[str, Any]
) -> None:
    """The scorer's own baseline: one ratio per step, largest vs summed rest.

    ``T => BIG.AUX`` is still 5/60, but ``BIG => HALF_A.HALF_B.AUX`` is now
    30 against 30 + 5, a single ratio of 30/35 instead of three pooled ones.
    Both definitions leave the auxiliary dominating through the reagent step.
    """
    expected = statistics.harmonic_mean([5 / 60, 30 / 35])
    assert record["balance"] == pytest.approx(expected)
    assert record["depth"] == 2


def test_blocklist_leaves_only_the_genuine_coupling(
    record: Dict[str, Any]
) -> None:
    """Removing AUX kills the reagent step's only pair and two of three others."""
    result = afa.recompute_route(record, blocked={"AUX": "the auxiliary"})
    assert result["n_ratios"] == 1
    assert result["balance"] == pytest.approx(1.0)
    assert result["score"] == pytest.approx(rts.route_score(2, 1.0))
    assert result["n_removed"] == 2  # one occurrence in each step
    assert result["steps_touched"] == 2
    assert result["fallback"] is False


def test_depth_is_never_recomputed(record: Dict[str, Any]) -> None:
    """A filter drops reactants, never steps, so the band cannot change."""
    for cut in ({}, {"blocked": {"AUX": "x"}}, {"relative": 0.10}):
        result = afa.recompute_route(record, **cut)
        band_floor = 1.0 / (record["depth"] + 1)
        band_ceiling = 1.0 / record["depth"]
        assert band_floor < result["score"] <= band_ceiling


def test_arity_collapse_counters(record: Dict[str, Any]) -> None:
    """The 3+-reactant step falls to exactly 2 once the auxiliary is gone."""
    baseline = afa.recompute_route(record)
    assert baseline["arity3_kept"] == 1
    assert baseline["arity3_to_pair"] == 0
    assert baseline["arity3_to_small"] == 0

    filtered = afa.recompute_route(record, blocked={"AUX": "the auxiliary"})
    assert filtered["arity3_kept"] == 0
    assert filtered["arity3_to_pair"] == 1
    assert filtered["arity3_to_small"] == 0


def test_a_route_losing_every_ratio_falls_back(counts: None) -> None:
    """With no ratio left, ``B`` takes ``NEUTRAL_BALANCE`` as the scorer does."""
    route = {1: [["T => BIG.AUX", ""]]}
    tree = be.parse_route(route)
    result = rts.score_route(True, route)
    single = {
        "tree": tree,
        "depth": int(result["depth"]),
        "balance": float(result["balance"]),
        "score": float(result["synthesizability"]),
    }
    filtered = afa.recompute_route(single, blocked={"AUX": "the auxiliary"})
    assert filtered["fallback"] is True
    assert filtered["n_ratios"] == 0
    assert filtered["balance"] == pytest.approx(rts.NEUTRAL_BALANCE)


def test_unimolecular_steps_are_left_alone(counts: None) -> None:
    """A 1-reactant step is not counted as touched; it has no ratio either way."""
    route = {1: [["T => AUX", ""]], 2: [["BIG => HALF_A.HALF_B", ""]]}
    tree = be.parse_route(route)
    single = {"tree": tree, "depth": 1, "balance": 1.0, "score": 1.0}
    filtered = afa.recompute_route(single, blocked={"AUX": "the auxiliary"})
    assert filtered["n_removed"] == 0
    assert filtered["steps_touched"] == 0


# ---------------------------------------------------------------------------
# Aggregate measurement
# ---------------------------------------------------------------------------
def test_mechanism_kwargs_selects_the_right_mechanism() -> None:
    """Each name maps to the keyword arguments the report expects."""
    blocked = {"AUX": "x"}
    assert afa.mechanism_kwargs("none", blocked, 0.10) == {}
    assert afa.mechanism_kwargs("blocklist", blocked, 0.10) == {"blocked": blocked}
    assert afa.mechanism_kwargs("relative", blocked, 0.10) == {"relative": 0.10}
    assert afa.mechanism_kwargs("both", blocked, 0.10) == {
        "blocked": blocked,
        "relative": 0.10,
    }
    with pytest.raises(ValueError):
        afa.mechanism_kwargs("nonsense", blocked, 0.10)


def test_measure_reports_no_band_crossing(record: Dict[str, Any]) -> None:
    """The invariant the band section rests on, on a route that does move.

    ``B`` goes from 0.17 to 1.0 and ``S`` from 0.354 to 0.5, which is the whole
    width of the depth-2 band -- and still crosses neither divide, because the
    band itself never moves. 0.5 is the band ceiling, reached only at ``B = 1``,
    so ``>= 0.5`` does flip here: that is the single documented exception, a
    route sitting exactly on a divide.
    """
    records = [record, record]
    row = afa.measure(
        records, "blocklist", 0.7, blocked={"AUX": "the auxiliary"}
    )
    assert row["flips"] == 0
    assert row["cross_0.333"] == 0
    # S rises to exactly 1/D = 0.5, the divide itself: the exception the report
    # calls out, and the only way a B-only change can cross one.
    assert row["cross_0.500"] == len(records)
    assert row["mean_B"] == pytest.approx(1.0)
