"""Tests for `scripts/dataset/add_component_splits.py`.

Focused on the `--component-cols` mode, which copies a ready-made component assignment
across the SMILES join. That mode exists so a re-deduplicated dataset inherits the
previous run's component columns verbatim: the leak groups the held-out split is built
from must not move for reasons unrelated to the change under test.

The script lives under `scripts/`, not in the `retrotac` package, so it is loaded by
path rather than imported.
"""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "dataset" / "add_component_splits.py"


@pytest.fixture(scope="module")
def acs():
    """The add_component_splits module, loaded from its path under scripts/."""
    spec = importlib.util.spec_from_file_location("add_component_splits", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WH = "Cc1c(-c2ccc(C#N)cc2)nn(C[*:1])c1C"
LINKER = "C(=O)CCOCC([*:1])[*:2]"
E3 = "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1[*:2]"


def test_classify_fragments_assigns_by_dummy_labels(acs):
    assert acs.classify_fragments(f"{WH}.{LINKER}.{E3}") == (WH, LINKER, E3)
    # Order must not matter; the labels decide.
    assert acs.classify_fragments(f"{E3}.{WH}.{LINKER}") == (WH, LINKER, E3)


def test_classify_fragments_rejects_incomplete_decomposition(acs):
    assert acs.classify_fragments(f"{WH}.{LINKER}") is None
    assert acs.classify_fragments(f"{WH}.{WH}.{LINKER}.{E3}") is None


def test_component_cols_mode_copies_the_assignment_verbatim(acs):
    target = pd.DataFrame({"smiles": ["CCN", "CCCO"], "synthesizability": [0.4, 0.6]})
    split = pd.DataFrame(
        {
            "smiles": ["CCCO", "CCN", "c1ccccc1"],
            "wh_smiles": [WH, WH, WH],
            "linker_smiles": [LINKER, LINKER, LINKER],
            "e3_smiles": [E3, E3, E3],
        }
    )
    out = acs.add_component_splits(
        target, split, "smiles", "smiles", "default_pred_n0",
        component_cols=("wh_smiles", "linker_smiles", "e3_smiles"),
    )
    # Joined on SMILES, not on row position, and the target's own rows are preserved.
    assert out["smiles"].tolist() == ["CCN", "CCCO"]
    assert out["wh_smiles"].tolist() == [WH, WH]
    assert out["e3_smiles"].tolist() == [E3, E3]
    assert out["synthesizability"].tolist() == [0.4, 0.6]


def test_component_cols_mode_needs_no_pred_col(acs):
    """The whole point: a split CSV with no dot-joined prediction column still works."""
    target = pd.DataFrame({"smiles": ["CCN"]})
    split = pd.DataFrame({"smiles": ["CCN"], "warhead": [WH], "linker": [LINKER], "e3": [E3]})
    out = acs.add_component_splits(
        target, split, "smiles", "smiles", "default_pred_n0",
        component_cols=("warhead", "linker", "e3"),
    )
    assert out["wh_smiles"].tolist() == [WH]
    assert out["linker_smiles"].tolist() == [LINKER]


def test_component_cols_mode_nans_a_partial_triple(acs):
    """Half a split must behave like a missing one, not leak a one-sided leak key."""
    target = pd.DataFrame({"smiles": ["CCN", "CCCO"]})
    split = pd.DataFrame(
        {
            "smiles": ["CCN", "CCCO"],
            "wh_smiles": [WH, WH],
            "linker_smiles": [LINKER, None],
            "e3_smiles": [E3, E3],
        }
    )
    out = acs.add_component_splits(
        target, split, "smiles", "smiles", "default_pred_n0",
        component_cols=("wh_smiles", "linker_smiles", "e3_smiles"),
    )
    assert out.loc[0, "wh_smiles"] == WH
    assert out.loc[1, ["wh_smiles", "linker_smiles", "e3_smiles"]].isna().all()


def test_unmatched_target_rows_get_nan_not_dropped(acs):
    target = pd.DataFrame({"smiles": ["CCN", "no_match_here"]})
    split = pd.DataFrame(
        {"smiles": ["CCN"], "wh_smiles": [WH], "linker_smiles": [LINKER], "e3_smiles": [E3]}
    )
    out = acs.add_component_splits(
        target, split, "smiles", "smiles", "default_pred_n0",
        component_cols=("wh_smiles", "linker_smiles", "e3_smiles"),
    )
    assert len(out) == 2
    assert out.loc[1, ["wh_smiles", "linker_smiles", "e3_smiles"]].isna().all()


def test_pred_col_mode_still_works(acs):
    """The original decomposition path must be untouched by the new mode."""
    target = pd.DataFrame({"smiles": ["CCN"]})
    split = pd.DataFrame({"SMILES": ["CCN"], "default_pred_n0": [f"{WH}.{LINKER}.{E3}"]})
    out = acs.add_component_splits(target, split, "smiles", "SMILES", "default_pred_n0")
    assert out["wh_smiles"].tolist() == [WH]
    assert out["linker_smiles"].tolist() == [LINKER]
    assert out["e3_smiles"].tolist() == [E3]
