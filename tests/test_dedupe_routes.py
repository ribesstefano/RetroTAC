"""Tests for `scripts/dataset/dedupe_routes.py`.

The properties under test are the ones the dataset's label distribution depends on:
duplicates are found by *molecule* (canonical SMILES) rather than by spelling, the
survivor is a uniform seeded draw rather than the best-scoring row, and the bias report
actually measures the difference between those two rules.

The script lives under `scripts/`, not in the `retrotac` package, so it is loaded by
path rather than imported.
"""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "dataset" / "dedupe_routes.py"


@pytest.fixture(scope="module")
def dr():
    """The dedupe_routes module, loaded from its path under scripts/."""
    spec = importlib.util.spec_from_file_location("dedupe_routes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: One molecule under three spellings (aromatic, reordered, Kekule), plus two distinct others.
PHENOL_SPELLINGS = ["c1ccccc1O", "Oc1ccccc1", "OC1=CC=CC=C1"]


def _frame():
    """Three phenol copies with different scores/resolved flags, then two other molecules."""
    return pd.DataFrame(
        {
            "smiles": PHENOL_SPELLINGS + ["CCN", "CCCO"],
            "synthesizability": [0.20, 0.90, 0.40, 0.50, 0.60],
            "resolved": ["True", "True", "False", "True", "True"],
            "tag": [0, 1, 2, 3, 4],
        }
    )


def test_canonical_keys_collapse_spellings(dr):
    keys = dr.canonical_keys(_frame()["smiles"])
    # All three phenol spellings must share one key; the other two must stay distinct.
    assert keys.iloc[0] == keys.iloc[1] == keys.iloc[2]
    assert keys.nunique() == 3


def test_canonical_keys_keep_unparseable_smiles_as_their_own_key(dr):
    # Two copies of the same garbage string still collapse; a different one stays separate.
    keys = dr.canonical_keys(pd.Series(["not_a_smiles", "not_a_smiles", "also_bad", "CCN"]))
    assert keys.iloc[0] == keys.iloc[1] == "not_a_smiles"
    assert keys.nunique() == 3
    assert keys.notna().all()


def test_dedupe_keeps_one_row_per_molecule_in_input_order(dr):
    deduped, dropped, keys = dr.dedupe_by_smiles(_frame(), "smiles", seed=42)
    assert len(deduped) == 3 and len(dropped) == 2
    tags = deduped["tag"].tolist()
    assert tags == sorted(tags)
    # Both non-duplicated molecules survive; exactly one phenol copy does.
    assert {3, 4}.issubset(tags)
    assert len(set(tags) & {0, 1, 2}) == 1


def test_survivor_is_a_uniform_draw_not_the_best_score(dr):
    """The whole point of the change: tag 1 (score 0.90) must not always win."""
    df = _frame()
    survivors = {
        dr.dedupe_by_smiles(df, "smiles", seed=s)[0]["tag"].iloc[0] for s in range(50)
    }
    assert survivors == {0, 1, 2}


def test_dedupe_is_seed_reproducible(dr):
    df = _frame()
    first = dr.dedupe_by_smiles(df, "smiles", seed=7)[0]["tag"].tolist()
    assert dr.dedupe_by_smiles(df, "smiles", seed=7)[0]["tag"].tolist() == first


def test_bias_report_shows_best_score_above_random(dr):
    df = _frame()
    deduped, _, keys = dr.dedupe_by_smiles(df, "smiles", seed=42)
    report = dr.describe_selection_bias(df, keys, deduped, "synthesizability", "resolved")
    # Best-of-N over phenol is 0.90, so the old rule's mean is (0.90+0.50+0.60)/3 ~= 0.6667.
    assert "0.666667" in report
    assert "Molecules whose copies carry more than one distinct target value: 1" in report
    assert "although a resolved copy existed" in report


def test_bias_report_counts_displaced_resolved_routes(dr):
    """When the draw keeps phenol's unresolved copy (tag 2), the report must say so."""
    df = _frame()
    seeds_keeping_tag2 = [
        s for s in range(50) if dr.dedupe_by_smiles(df, "smiles", seed=s)[0]["tag"].iloc[0] == 2
    ]
    assert seeds_keeping_tag2, "no seed in range kept the unresolved copy"
    deduped, _, keys = dr.dedupe_by_smiles(df, "smiles", seed=seeds_keeping_tag2[0])
    report = dr.describe_selection_bias(df, keys, deduped, "synthesizability", "resolved")
    assert "resolved copy existed: 1" in report


def test_bias_report_tolerates_missing_resolved_column(dr):
    df = _frame().drop(columns=["resolved"])
    deduped, _, keys = dr.dedupe_by_smiles(df, "smiles", seed=42)
    report = dr.describe_selection_bias(df, keys, deduped, "synthesizability", None)
    assert "resolved copy existed" not in report
    assert "mean of the kept rows" in report


def test_no_duplicates_is_a_no_op(dr):
    df = pd.DataFrame(
        {"smiles": ["CCN", "CCCO", "c1ccccc1O"], "synthesizability": [0.1, 0.2, 0.3], "tag": [0, 1, 2]}
    )
    deduped, dropped, _ = dr.dedupe_by_smiles(df, "smiles", seed=42)
    assert dropped.empty
    assert deduped["tag"].tolist() == [0, 1, 2]


# ── --strategy best: the original rule, kept for reproducing earlier runs ─────


def test_best_strategy_keeps_resolved_then_highest_score(dr):
    deduped, dropped, _ = dr.dedupe_by_smiles(
        _frame(), "smiles", seed=42, strategy="best", resolved_col="resolved", target_col="synthesizability"
    )
    # Phenol copies: tag 1 is resolved and scores 0.90, so it must win every time.
    assert deduped["tag"].tolist() == [1, 3, 4]
    assert dropped["tag"].tolist() == [0, 2]


def test_best_strategy_ignores_the_seed(dr):
    df = _frame()
    kept = {
        tuple(
            dr.dedupe_by_smiles(
                df, "smiles", seed=s, strategy="best", resolved_col="resolved", target_col="synthesizability"
            )[0]["tag"]
        )
        for s in range(10)
    }
    assert kept == {(1, 3, 4)}


def test_best_strategy_prefers_a_resolved_route_over_a_higher_score(dr):
    """Resolved-first must outrank the score, which is the point of the original rule."""
    df = pd.DataFrame(
        {
            "smiles": ["c1ccccc1O", "Oc1ccccc1"],
            "synthesizability": [0.99, 0.10],
            "resolved": ["False", "True"],
            "tag": [0, 1],
        }
    )
    deduped, _, _ = dr.dedupe_by_smiles(
        df, "smiles", seed=42, strategy="best", resolved_col="resolved", target_col="synthesizability"
    )
    assert deduped["tag"].tolist() == [1]


def test_random_is_the_default_strategy(dr):
    """The default must be the uniform draw, not the original best-score rule."""
    df = _frame()
    survivors = {dr.dedupe_by_smiles(df, "smiles", seed=s)[0]["tag"].iloc[0] for s in range(50)}
    assert survivors == {0, 1, 2}
    assert dr.STRATEGIES[0] == "random"


def test_best_strategy_requires_its_columns(dr):
    with pytest.raises(ValueError, match="needs both a resolved column"):
        dr.dedupe_by_smiles(_frame(), "smiles", seed=42, strategy="best")


def test_unknown_strategy_raises(dr):
    with pytest.raises(ValueError, match="Unknown strategy"):
        dr.dedupe_by_smiles(_frame(), "smiles", seed=42, strategy="newest")
