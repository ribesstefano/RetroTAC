"""Maths checks for the route scorer, ``retro_scores/route_scores/route_tree_score.py``.

Pins down by hand what the module computes, so a refactor cannot quietly change
the label the models are trained on:

* :func:`parse_route` recovers the target, steps and leaves of a branched route;
* :func:`route_depth` is the longest linear sequence, not the step count;
* :func:`fragment_balance` is the harmonic mean of the expected pairwise ratios,
  and ``None`` when no step joins two fragments;
* :func:`route_score` satisfies ``S(1,1) = 1``, ``S(1,0) = 1/2``, ``S(2,1) = 1/2``;
* the four tiers return the right tier and anchor score;
* **the depth bands do not overlap**: the best score at depth ``D + 1`` is
  strictly below the worst at depth ``D``, for ``D = 1..10``. That is the whole
  point of the rewrite -- it is what removes the depth inversion -- so it is
  checked as an inequality over the band bounds rather than trusted to the
  docstring.

The balance tests monkeypatch ``heavy_atoms`` so the expected ratios are exact
integers and the arithmetic is checkable by eye; RDKit is not needed for them.
The rest runs either way.

Run with the repo's pytest configuration::

    pytest tests/test_route_tree_score.py
"""
from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCORER_PATH = REPO_ROOT / "retro_scores" / "route_scores" / "route_tree_score.py"


def _load_scorer():
    """Import the scorer by path, bypassing the package ``__init__``.

    ``retro_scores.route_scores.__init__`` imports aizynthfinder, which was
    dropped project-wide; loading the file directly keeps the test runnable in
    the base environment.
    """
    spec = importlib.util.spec_from_file_location("route_tree_score", SCORER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["route_tree_score"] = module
    spec.loader.exec_module(module)
    return module


rts = _load_scorer()


# T -> A + BB; A -> B + C.  Longest linear sequence is 2 reactions; BB, B and C
# are the building blocks.
BRANCHED_ROUTE = {
    1: [["T => A.BB", ""]],
    2: [["A => B.C", ""]],
}

ONE_STEP_ROUTE = {1: [["T => A.B", ""]]}

UNIMOLECULAR_ROUTE = {
    1: [["T => A", ""]],
    2: [["A => B", ""]],
}


@pytest.fixture
def fake_heavy_atoms(monkeypatch):
    """Replace ``heavy_atoms`` with a fixed table, so ratios are exact.

    ``heavy_atoms`` is ``lru_cache``-wrapped on the module, so the patch has to
    replace the attribute rather than the underlying function; everything in
    this module calls it through the module global.
    """
    counts = {"T": 100, "A": 60, "B": 40, "C": 20, "BB": 30, "D": 10}

    def _lookup(smiles: str) -> int:
        return counts[smiles]

    monkeypatch.setattr(rts, "heavy_atoms", _lookup)
    return counts


# ---------------------------------------------------------------------------
# parse_route
# ---------------------------------------------------------------------------
def test_parse_route_recovers_the_tree_of_a_branched_route():
    tree = rts.parse_route(BRANCHED_ROUTE)
    assert tree["steps"] == [("T", ["A", "BB"]), ("A", ["B", "C"])]
    assert tree["products"] == {"T", "A"}
    assert tree["reactants"] == {"A", "BB", "B", "C"}
    # A is both a product and a reactant, so it is not a building block.
    assert tree["leaves"] == {"BB", "B", "C"}
    assert tree["roots"] == {"T"}
    assert tree["target"] == "T"


def test_parse_route_reads_a_dict_with_no_route_as_empty():
    tree = rts.parse_route(None)
    assert tree["steps"] == []
    assert tree["target"] is None


def test_parse_route_splits_reactants_on_the_dot():
    tree = rts.parse_route({1: [["T => A.B.C", ""]]})
    assert tree["steps"] == [("T", ["A", "B", "C"])]


def test_parse_route_skips_entries_without_an_arrow():
    tree = rts.parse_route({1: [["not a reaction", ""]], 2: [["T => A.B", ""]]})
    assert tree["steps"] == [("T", ["A", "B"])]


def test_parse_route_picks_the_deepest_root_when_there_are_several():
    # Two disconnected roots: T is two reactions deep, X only one.
    route = {1: [["T => A.BB", ""], ["X => D.BB", ""]], 2: [["A => B.C", ""]]}
    assert rts.parse_route(route)["target"] == "T"


# ---------------------------------------------------------------------------
# route_depth
# ---------------------------------------------------------------------------
def test_route_depth_is_one_for_a_one_step_route():
    assert rts.route_depth(rts.parse_route(ONE_STEP_ROUTE)) == 1


def test_route_depth_is_two_for_a_two_level_branched_route():
    assert rts.route_depth(rts.parse_route(BRANCHED_ROUTE)) == 2


def test_route_depth_counts_the_longest_path_not_the_step_count():
    # Three steps, but T -> A -> B is the only chain: depth 2, not 3.
    route = {1: [["T => A.BB", ""], ["T => A.D", ""]], 2: [["A => B.C", ""]]}
    tree = rts.parse_route(route)
    assert len(tree["steps"]) == 3
    assert rts.route_depth(tree) == 2


def test_route_depth_is_at_least_one_even_with_no_root():
    assert rts.route_depth(rts.parse_route(None)) == 1


# ---------------------------------------------------------------------------
# fragment_balance
# ---------------------------------------------------------------------------
def test_fragment_balance_is_the_harmonic_mean_of_the_pairwise_ratios(
    fake_heavy_atoms,
):
    tree = rts.parse_route(BRANCHED_ROUTE)
    balance, n_pairs = rts.fragment_balance(tree)
    # T => A.BB gives 30/60; A => B.C gives 20/40.
    expected = statistics.harmonic_mean([30 / 60, 20 / 40])
    assert n_pairs == 2
    assert balance == pytest.approx(expected)


def test_fragment_balance_takes_every_pair_of_a_three_reactant_step(
    fake_heavy_atoms,
):
    tree = rts.parse_route({1: [["T => A.B.C", ""]]})
    balance, n_pairs = rts.fragment_balance(tree)
    # (A,B) = 40/60, (A,C) = 20/60, (B,C) = 20/40 -- three ratios, not one.
    expected = statistics.harmonic_mean([40 / 60, 20 / 60, 20 / 40])
    assert n_pairs == 3
    assert balance == pytest.approx(expected)


def test_fragment_balance_is_one_for_an_equal_split(fake_heavy_atoms):
    balance, n_pairs = rts.fragment_balance(rts.parse_route({1: [["T => B.B", ""]]}))
    assert n_pairs == 1
    assert balance == pytest.approx(1.0)


def test_fragment_balance_is_none_for_a_unimolecular_only_route(fake_heavy_atoms):
    assert rts.fragment_balance(rts.parse_route(UNIMOLECULAR_ROUTE)) == (None, 0)


def test_fragment_balance_skips_pairs_with_a_zero_atom_side(monkeypatch):
    monkeypatch.setattr(rts, "heavy_atoms", {"T": 10, "A": 5, "B": 0}.__getitem__)
    assert rts.fragment_balance(rts.parse_route({1: [["T => A.B", ""]]})) == (None, 0)


# ---------------------------------------------------------------------------
# route_score
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "depth, balance, expected",
    [
        (1, 1.0, 1.0),
        (1, 0.0, 0.5),
        (2, 1.0, 0.5),
        (2, 0.0, 1 / 3),
        (3, 1.0, 1 / 3),
    ],
)
def test_route_score_matches_the_closed_form(depth, balance, expected):
    assert rts.route_score(depth, balance) == pytest.approx(expected)


def test_route_score_is_strictly_increasing_in_balance_at_fixed_depth():
    scores = [rts.route_score(2, value / 10) for value in range(11)]
    assert all(later > earlier for earlier, later in zip(scores, scores[1:]))


def test_route_score_floors_depth_at_one():
    assert rts.route_score(0, 1.0) == pytest.approx(rts.route_score(1, 1.0))


@pytest.mark.parametrize("depth", range(1, 11))
def test_depth_bands_do_not_overlap(depth):
    """The best score at depth+1 is strictly below the worst at depth.

    ``B`` lives in (0, 1]: every ratio entering the harmonic mean is strictly
    positive, so ``B = 0`` is unattainable and the open lower bound ``1/(D+1)``
    is never reached. The band for depth ``D`` is therefore ``(1/(D+1), 1/D]``,
    and the one for ``D+1`` tops out at exactly ``1/(D+1)``. A deeper route can
    thus never match, let alone outscore, a shallower one -- which is the
    property the previous weighted-sum score lacked.
    """
    best_deeper = rts.route_score(depth + 1, 1.0)
    worst_here = rts.route_score(depth, 0.0)
    assert best_deeper == pytest.approx(worst_here)
    # With any attainable balance the inequality is strict.
    assert best_deeper < rts.route_score(depth, 1e-9)
    assert rts.route_score(depth + 1, 1.0) < rts.route_score(depth, 0.5)


# ---------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------
def test_purchasable_tier_is_resolved_with_an_empty_route():
    result = rts.score_route(True, {})
    assert result["tier"] == "purchasable"
    assert result["synthesizability"] == rts.PURCHASABLE_SCORE
    assert result["depth"] is None


def test_unsolved_tier_is_unresolved_with_an_empty_route():
    result = rts.score_route(False, {})
    assert result["tier"] == "unsolved"
    assert result["synthesizability"] == rts.UNRESOLVED_SCORE


def test_partial_tier_is_unresolved_with_a_route():
    result = rts.score_route(False, ONE_STEP_ROUTE)
    assert result["tier"] == "partial"
    assert result["synthesizability"] == rts.UNRESOLVED_SCORE


def test_solved_tier_scores_the_tree(fake_heavy_atoms):
    result = rts.score_route(True, BRANCHED_ROUTE)
    assert result["tier"] == "solved"
    assert result["depth"] == 2
    assert result["n_steps"] == 2
    assert result["n_BB"] == 3
    assert result["balance_fallback"] is False
    assert result["synthesizability"] == pytest.approx(
        rts.route_score(2, result["balance"])
    )


def test_solved_route_with_no_coupling_falls_back_to_the_neutral_balance(
    fake_heavy_atoms,
):
    result = rts.score_route(True, UNIMOLECULAR_ROUTE)
    assert result["tier"] == "solved"
    assert result["balance_fallback"] is True
    assert result["balance"] == rts.NEUTRAL_BALANCE
    assert result["synthesizability"] == pytest.approx(
        rts.route_score(2, rts.NEUTRAL_BALANCE)
    )


def test_anchors_bracket_every_attainable_route_score():
    # 1.0 is the ceiling of the solved range, so the three groups are ordered.
    assert rts.UNRESOLVED_SCORE < rts.route_score(1, 0.0)
    assert rts.route_score(1, 1.0) < rts.PURCHASABLE_SCORE


def test_unparseable_route_cell_scores_as_unsolved():
    result = rts.score_route(True, {1: [["no arrow here", ""]]})
    assert result["tier"] == "unsolved"
    assert result["synthesizability"] == rts.UNRESOLVED_SCORE


# ---------------------------------------------------------------------------
# parse_route_cell
# ---------------------------------------------------------------------------
def test_parse_route_cell_reads_a_literal_string():
    assert rts.parse_route_cell("{1: [['T => A.B', '']]}") == {1: [["T => A.B", ""]]}


def test_parse_route_cell_passes_a_dict_through():
    assert rts.parse_route_cell(ONE_STEP_ROUTE) == ONE_STEP_ROUTE


@pytest.mark.parametrize("raw", ["", "   ", None, float("nan"), "not a literal", "[1, 2]"])
def test_parse_route_cell_reads_anything_unusable_as_empty(raw):
    assert rts.parse_route_cell(raw) == {}
