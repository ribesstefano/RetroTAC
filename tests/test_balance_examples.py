"""Tests for ``scripts/score_analysis/balance_examples.py``.

Covers the two pieces of logic the script owns -- everything else it does is
delegated to the shipped scorer, which ``test_route_tree_score.py`` pins down:

* :func:`is_small`, the fragment classifier, on both its absolute and its
  relative criterion, including the off-by-one at the boundary (the absolute cut
  is **strict**, so ``--small-max-ha 5`` selects 1 to 4 heavy atoms);
* the cut logic -- :func:`step_pairs`, :func:`keep_pair`,
  :func:`balance_from_pairs` and :func:`recompute` -- on a small synthetic route
  whose expected ratios can be read off by hand.

Heavy-atom counts are injected by monkeypatching the scorer's ``heavy_atoms``,
so the arithmetic is exact and RDKit is not needed.

Run with the repo's pytest configuration::

    pytest tests/test_balance_examples.py
"""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "score_analysis" / "balance_examples.py"


def _load_script():
    """Import the analysis script by path; it is not an installed module."""
    spec = importlib.util.spec_from_file_location("balance_examples", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["balance_examples"] = module
    spec.loader.exec_module(module)
    return module


be = _load_script()
rts = be.rts

# T => BIG.SMALL (one tiny reagent on a large intermediate) and
# BIG => HALF_A.HALF_B (a balanced coupling). The lopsided first step is what
# a cut is meant to remove.
SYNTHETIC_ROUTE = {
    1: [["T => BIG.SMALL", ""]],
    2: [["BIG => HALF_A.HALF_B", ""]],
}

#: Heavy-atom counts for the synthetic route. SMALL has 1, so every absolute
#: cut above 1 drops it; BIG has 60, so SMALL is 1/60 of it.
COUNTS = {"T": 61, "BIG": 60, "SMALL": 1, "HALF_A": 30, "HALF_B": 30}

LOPSIDED = 1 / 60
BALANCED = 30 / 30


@pytest.fixture(autouse=True)
def fake_heavy_atoms(monkeypatch):
    """Inject the synthetic heavy-atom counts into the script and the scorer.

    The script binds ``heavy_atoms`` as a module-level alias of the scorer's
    function, so both names have to be patched for the whole call graph to see
    the fake counts.
    """

    def _lookup(smiles: str) -> int:
        return COUNTS[smiles]

    monkeypatch.setattr(rts, "heavy_atoms", _lookup)
    monkeypatch.setattr(be, "heavy_atoms", _lookup)
    return COUNTS


@pytest.fixture
def record():
    """The synthetic route as :func:`load_routes` would hand it to the report."""
    tree = be.parse_route(SYNTHETIC_ROUTE)
    balance, _n_pairs = be.fragment_balance(tree)
    depth = be.route_depth(tree)
    return {
        "source": "synthetic",
        "row": 0,
        "smiles": "T",
        "tree": tree,
        "pairs": be.route_pairs(tree),
        "depth": depth,
        "balance": balance,
        "score": be.route_score(depth, balance),
        "n_steps": len(tree["steps"]),
        "n_BB": len(tree["leaves"]),
        "fallback": False,
        "building_blocks": ["SMALL", "HALF_A"],
    }


# ---------------------------------------------------------------------------
# is_small
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "reactant_ha, max_ha, expected",
    [
        (1, 5, True),
        (4, 5, True),
        (5, 5, False),  # the absolute cut is strict: 5 is not sub-5
        (6, 5, False),
        (0, 1, True),
        (1, 1, False),
    ],
)
def test_is_small_absolute_criterion_is_strict(reactant_ha, max_ha, expected):
    assert be.is_small(reactant_ha, 100, max_ha=max_ha) is expected


@pytest.mark.parametrize(
    "reactant_ha, product_ha, relative, expected",
    [
        (1, 60, 0.10, True),
        (5, 60, 0.10, True),
        (6, 60, 0.10, False),  # exactly 10% of the product: not below it
        (7, 60, 0.10, False),
        (30, 60, 0.10, False),
        (30, 60, 0.60, True),  # a big cut calls even an equal half "small"
    ],
)
def test_is_small_relative_criterion_scales_with_the_product(
    reactant_ha, product_ha, relative, expected
):
    assert be.is_small(reactant_ha, product_ha, relative=relative) is expected


def test_is_small_with_no_criterion_calls_nothing_small():
    assert be.is_small(1, 100) is False


def test_is_small_prefers_the_absolute_criterion_when_both_are_given():
    # max_ha wins, so the two sweeps in the report stay one-criterion-at-a-time.
    assert be.is_small(10, 100, max_ha=5, relative=0.99) is False


# ---------------------------------------------------------------------------
# step_pairs
# ---------------------------------------------------------------------------
def test_step_pairs_yields_nothing_for_a_unimolecular_step():
    assert be.step_pairs("T", ["BIG"]) == []


def test_step_pairs_yields_the_min_over_max_ratio():
    (pair,) = be.step_pairs("T", ["BIG", "SMALL"])
    assert pair["ratio"] == pytest.approx(LOPSIDED)
    assert pair["product_ha"] == 61
    assert {pair["left_ha"], pair["right_ha"]} == {60, 1}


def test_step_pairs_yields_every_pair_of_a_three_reactant_step():
    pairs = be.step_pairs("T", ["BIG", "HALF_A", "SMALL"])
    assert len(pairs) == 3  # n(n-1)/2 for n = 3
    assert sorted(round(pair["ratio"], 6) for pair in pairs) == sorted(
        round(value, 6) for value in (30 / 60, 1 / 60, 1 / 30)
    )


def test_step_pairs_skips_a_pair_whose_smaller_side_has_no_heavy_atoms(monkeypatch):
    monkeypatch.setattr(be, "heavy_atoms", {"T": 10, "BIG": 10, "SMALL": 0}.__getitem__)
    assert be.step_pairs("T", ["BIG", "SMALL"]) == []


# ---------------------------------------------------------------------------
# keep_pair
# ---------------------------------------------------------------------------
def test_keep_pair_drops_a_pair_when_either_side_is_small():
    (lopsided,) = be.step_pairs("T", ["BIG", "SMALL"])
    (balanced,) = be.step_pairs("BIG", ["HALF_A", "HALF_B"])
    assert be.keep_pair(lopsided, max_ha=5) is False
    assert be.keep_pair(balanced, max_ha=5) is True


def test_keep_pair_with_no_cut_keeps_everything():
    (lopsided,) = be.step_pairs("T", ["BIG", "SMALL"])
    assert be.keep_pair(lopsided) is True


def test_keep_pair_relative_cut_judges_against_the_product():
    (lopsided,) = be.step_pairs("T", ["BIG", "SMALL"])
    assert be.keep_pair(lopsided, relative=0.10) is False
    # 1 heavy atom is 1/61 of the product, so a 1% cut tolerates it.
    assert be.keep_pair(lopsided, relative=0.01) is True


# ---------------------------------------------------------------------------
# balance_from_pairs
# ---------------------------------------------------------------------------
def test_balance_from_pairs_harmonic_pooled_matches_the_shipped_balance(record):
    balance, n_pairs = be.balance_from_pairs(record["pairs"])
    assert n_pairs == 2
    assert balance == pytest.approx(record["balance"])
    assert balance == pytest.approx(statistics.harmonic_mean([LOPSIDED, BALANCED]))


def test_balance_from_pairs_arithmetic_pooled_is_less_punitive(record):
    harmonic, _ = be.balance_from_pairs(record["pairs"], "harmonic_pooled")
    arithmetic, _ = be.balance_from_pairs(record["pairs"], "arithmetic_pooled")
    assert arithmetic == pytest.approx(statistics.fmean([LOPSIDED, BALANCED]))
    assert arithmetic > harmonic


def test_balance_from_pairs_per_step_gives_each_step_one_vote():
    # Three reactants in one step: pooled sees 3 ratios, per_step sees 1 value.
    tree = be.parse_route({1: [["T => BIG.HALF_A.SMALL", ""]]})
    pairs = be.route_pairs(tree)
    ratios = [pair["ratio"] for pair in pairs]
    pooled, n_pooled = be.balance_from_pairs(pairs, "harmonic_pooled")
    per_step, n_per_step = be.balance_from_pairs(pairs, "per_step")
    assert n_pooled == n_per_step == 3  # both report the ratio count
    assert pooled == pytest.approx(statistics.harmonic_mean(ratios))
    # One step, so the harmonic-of-harmonic collapses to the same number here.
    assert per_step == pytest.approx(pooled)


def test_balance_from_pairs_per_step_differs_once_steps_have_unequal_arity():
    tree = be.parse_route(
        {1: [["T => BIG.HALF_A.SMALL", ""]], 2: [["BIG => HALF_A.HALF_B", ""]]}
    )
    pairs = be.route_pairs(tree)
    pooled, _ = be.balance_from_pairs(pairs, "harmonic_pooled")
    per_step, _ = be.balance_from_pairs(pairs, "per_step")
    assert pooled != pytest.approx(per_step)


def test_balance_from_pairs_returns_none_when_no_pair_survives():
    assert be.balance_from_pairs([]) == (None, 0)


def test_balance_from_pairs_rejects_an_unknown_aggregation(record):
    with pytest.raises(ValueError, match="unknown aggregation"):
        be.balance_from_pairs(record["pairs"], "median")


# ---------------------------------------------------------------------------
# recompute
# ---------------------------------------------------------------------------
def test_recompute_with_no_cut_reproduces_the_shipped_score(record):
    result = be.recompute(record)
    assert result["fallback"] is False
    assert result["n_ratios"] == 2
    assert result["balance"] == pytest.approx(record["balance"])
    assert result["score"] == pytest.approx(record["score"])


def test_recompute_drops_the_lopsided_step_and_raises_the_score(record):
    result = be.recompute(record, max_ha=5)
    assert result["n_ratios"] == 1
    assert result["balance"] == pytest.approx(BALANCED)
    assert result["score"] == pytest.approx(be.route_score(record["depth"], BALANCED))
    assert result["score"] > record["score"]


def test_recompute_keeps_the_depth_fixed(record):
    # A cut removes ratios, never steps, so D -- and the score band -- is fixed.
    for cut in ({}, {"max_ha": 5}, {"relative": 0.10}, {"max_ha": 100}):
        result = be.recompute(record, **cut)
        band_low = 1.0 / (record["depth"] + 1)
        band_high = 1.0 / record["depth"]
        assert band_low < result["score"] <= band_high


def test_recompute_falls_back_to_the_neutral_balance_when_every_pair_is_cut(record):
    result = be.recompute(record, max_ha=100)
    assert result["fallback"] is True
    assert result["n_ratios"] == 0
    assert result["balance"] == rts.NEUTRAL_BALANCE
    assert result["score"] == pytest.approx(
        be.route_score(record["depth"], rts.NEUTRAL_BALANCE)
    )


def test_recompute_relative_cut_matches_the_absolute_one_on_this_route(record):
    # SMALL is 1/61 of the target and 1/60 of BIG, so a 10% relative cut and a
    # sub-5-heavy-atom cut remove exactly the same pair here.
    assert be.recompute(record, relative=0.10)["balance"] == pytest.approx(
        be.recompute(record, max_ha=5)["balance"]
    )


# ---------------------------------------------------------------------------
# Small-fragment collection and building blocks
# ---------------------------------------------------------------------------
def test_collect_small_occurrences_finds_the_reagent_and_its_building_block_flag(
    record,
):
    occurrences, totals = be.collect_small_occurrences([record], max_ha=5)
    assert totals == {"n_multi_steps": 2, "n_steps_with_small": 1}
    assert len(occurrences) == 1
    row = occurrences.iloc[0]
    assert row["smiles"] == "SMALL"
    assert row["ha"] == 1
    assert row["product_ha"] == 61
    assert bool(row["in_building_blocks"]) is True


def test_collect_small_occurrences_is_empty_below_the_smallest_fragment(record):
    occurrences, totals = be.collect_small_occurrences([record], max_ha=1)
    assert occurrences.empty
    assert totals["n_steps_with_small"] == 0


def test_has_duplicate_reaction_spots_a_repeated_step():
    once = be.parse_route(SYNTHETIC_ROUTE)
    twice = be.parse_route({1: [["T => BIG.SMALL", ""], ["T => BIG.SMALL", ""]]})
    assert be._has_duplicate_reaction(once) is False
    assert be._has_duplicate_reaction(twice) is True


# ---------------------------------------------------------------------------
# parse_building_blocks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        (["Br", "Cl"], ["Br", "Cl"]),
        ("['Br', 'Cl']", ["Br", "Cl"]),
        ("", []),
        (None, []),
        (float("nan"), []),
        ("not a literal", []),
        ("{'Br': 1}", []),
    ],
)
def test_parse_building_blocks(raw, expected):
    assert be.parse_building_blocks(raw) == expected


# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------
def test_cli_defaults_match_the_documented_behaviour():
    args = be.parse_args([])
    assert args.input == list(be.DEFAULT_INPUTS)
    assert args.small_max_ha == 5
    assert args.relative_cut == pytest.approx(0.10)
    assert args.top == 30
    assert args.n_examples == 12
    assert args.threshold == pytest.approx(rts.CLASSIFICATION_THRESHOLD)
    assert args.variants is False
    assert args.output == "outputs/route_score_analysis/balance_examples.txt"


def test_cli_overrides_are_picked_up():
    args = be.parse_args(
        ["--input", "a.csv", "--small-max-ha", "7", "--relative-cut", "0.2", "--variants"]
    )
    assert args.input == ["a.csv"]
    assert args.small_max_ha == 7
    assert args.relative_cut == pytest.approx(0.2)
    assert args.variants is True


# ---------------------------------------------------------------------------
# A whole report over the synthetic route
# ---------------------------------------------------------------------------
def test_the_report_sections_render_over_one_synthetic_route(record):
    args = argparse.Namespace(
        input=["synthetic.csv"],
        output="unused.txt",
        small_max_ha=5,
        relative_cut=0.10,
        top=10,
        n_examples=3,
        threshold=rts.CLASSIFICATION_THRESHOLD,
        variants=True,
    )
    records = [record]
    occurrences, totals = be.collect_small_occurrences(records, args.small_max_ha)
    report = "\n".join(
        be.section_header(args, records)
        + be.section_taxonomy(occurrences, totals, args)
        + be.section_worst_ratios(records, args)
        + be.section_largest_moves(records, args)
        + be.section_corner_cases(records, args)
        + be.section_threshold_sweep(records, args)
        + be.section_variants(records, args)
        + be.section_balance_signal(records)
    )
    for heading in (
        "SMALL-FRAGMENT TAXONOMY",
        "WORST PAIRWISE RATIOS",
        "ROUTES THAT MOVE MOST UNDER THE CUT",
        "CORNER CASES",
        "THRESHOLD SWEEP",
        "B-AGGREGATION VARIANTS",
        "WHAT B CORRELATES WITH",
    ):
        assert heading in report
    assert "SMALL" in report
