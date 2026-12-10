"""Tests for the component-leakage constraint in `scripts/dataset/isolate_heldout.py`.

The guarantee under test is the one the whole constraint exists for: once rows are
partitioned into leak groups and the selection only ever takes whole groups, no
constrained component scaffold can appear on both sides of the split. Everything here
runs on tiny synthetic frames -- the expensive parts of the script (pairwise Tanimoto,
Butina, the cutoff sweep) are not exercised, since they were already there and are
unchanged by the constraint.

The script lives under `scripts/`, not in the `retrotac` package, so it is loaded by
path rather than imported.
"""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from rdkit import Chem  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "dataset" / "isolate_heldout.py"


@pytest.fixture(scope="module")
def ih():
    """The isolate_heldout module, loaded from its path under scripts/."""
    spec = importlib.util.spec_from_file_location("isolate_heldout", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A real pair of PROTAC warheads sharing one scaffold, plus an unrelated third.
WARHEAD_A = "Cc1c(-c2ccc(C#N)c(Cl)c2)nn(C[*:1])c1C"
WARHEAD_A_ANALOGUE = "Cc1c(-c2ccc(C#N)c(Cl)c2)nn(CC[*:1])c1C"  # one CH2 longer
WARHEAD_B = "O=C(N[*:1])c1ccc(N2CCOCC2)cc1"
LINKER = "C(=O)CCOCC[*:2]"
E3 = "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1[*:2]"


#: Attachment on an aromatic ring nitrogen: deleting the dummy leaves a valence RDKit
#: refuses to sanitize, so this one only keys at all because the dummy is capped with H.
WARHEAD_RING_N = "ONC1CCc2cc(-c3cn([*:1])nc3-c3ccncc3)ccc21"


def test_strip_dummy_atoms_handles_ring_nitrogen_attachment(ih):
    """The 38 warheads in this dataset that deletion-based stripping dropped must still key."""
    assert ih.strip_dummy_atoms(WARHEAD_RING_N) == "ONC1CCc2cc(-c3c[nH]nc3-c3ccncc3)ccc21"
    assert ih.component_scaffold(WARHEAD_RING_N, "generic") is not None


def test_strip_dummy_atoms_removes_attachment_points(ih):
    bare = ih.strip_dummy_atoms(WARHEAD_A)
    assert "*" not in bare
    # The same warhead cut one atom further along must reduce to a different molecule but
    # the same scaffold -- that is what lets the leak group catch the analogue pair.
    assert ih.strip_dummy_atoms(WARHEAD_A_ANALOGUE) != bare
    assert ih.component_scaffold(WARHEAD_A, "generic") == ih.component_scaffold(
        WARHEAD_A_ANALOGUE, "generic"
    )


@pytest.mark.parametrize("missing", [None, float("nan"), "", "not-a-smiles"])
def test_component_scaffold_tolerates_missing_components(ih, missing):
    """A row we can't key is left unconstrained rather than crashing the split."""
    assert ih.component_scaffold(missing, "generic") is None


def test_component_scaffold_acyclic_falls_back_to_the_molecule(ih):
    """PEG/alkyl components have an empty Murcko scaffold; the key must stay defined."""
    peg = "CCOCCOCC[*:1]"
    assert ih.component_scaffold(peg, "murcko") == ih.strip_dummy_atoms(peg)


def test_component_scaffold_granularities_are_nested(ih):
    """Coarser keys must merge at least as much as finer ones, or the report's claim breaks."""
    pairs = [(WARHEAD_A, WARHEAD_A_ANALOGUE), (WARHEAD_A, WARHEAD_B)]
    for finer, coarser in (("exact", "murcko"), ("murcko", "generic")):
        for left, right in pairs:
            same_finer = ih.component_scaffold(left, finer) == ih.component_scaffold(right, finer)
            same_coarser = ih.component_scaffold(left, coarser) == ih.component_scaffold(right, coarser)
            assert not same_finer or same_coarser, (finer, coarser, left, right)


def test_union_components_merges_across_partitions(ih):
    """Rows sharing a key in *any* partition land in one component; missing keys link nothing."""
    first = pd.Series(["x", "x", "y", None, None])
    second = pd.Series(["p", None, "p", None, "q"])
    labels = ih.union_components([first, second])
    assert labels[0] == labels[1] == labels[2]  # 0-1 via "x", 0-2 via "p"
    assert len({labels[0], labels[3], labels[4]}) == 3  # key-less rows stay on their own


def test_fill_groups_to_target_never_splits_a_group(ih):
    groups = [list(range(0, 40)), list(range(40, 50)), list(range(50, 60)), list(range(60, 100))]
    selected = set(ih._fill_groups_to_target(groups, target=20, seed=1, slack=0.1))
    for group in groups:
        overlap = len(selected & set(group))
        assert overlap in (0, len(group))


def test_fill_groups_to_target_skips_groups_that_blow_the_target(ih):
    """A big group must not inflate the held-out set past target * (1 + slack)."""
    groups = [list(range(0, 10)), list(range(10, 20)), list(range(20, 900))]
    selected = ih._fill_groups_to_target(groups, target=20, seed=0, slack=0.1)
    assert len(selected) == 20


def test_fill_groups_to_target_always_takes_something(ih):
    """Even when every group overshoots, the selection is non-empty rather than silently void."""
    selected = ih._fill_groups_to_target([list(range(500))], target=10, seed=0, slack=0.1)
    assert len(selected) == 500


def _frame(warheads):
    """A minimal frame with the three component columns the leakage report reads."""
    return pd.DataFrame(
        {
            "smiles": [f"C{i}" for i in range(len(warheads))],
            "wh_smiles": warheads,
            "linker_smiles": [LINKER] * len(warheads),
            "e3_smiles": [E3] * len(warheads),
        }
    )


def test_whole_group_selection_leaves_no_warhead_leakage(ih):
    """The end-to-end guarantee: group, fill, measure -- the constrained column reads 0."""
    warheads = [WARHEAD_A, WARHEAD_A_ANALOGUE, WARHEAD_B] * 20
    df = _frame(warheads)
    groups, summary = ih.build_leak_groups(df, ["wh_smiles"], "generic")
    assert "Leak groups" in summary

    selected = ih._fill_groups_to_target(
        ih._labels_to_groups(groups.to_numpy()), target=len(df) // 3, seed=7, slack=0.5
    )
    is_heldout = np.zeros(len(df), dtype=bool)
    is_heldout[selected] = True
    assert is_heldout.any() and not is_heldout.all()

    _, table = ih.describe_component_leakage(
        df[~is_heldout], df[is_heldout], ih.DEFAULT_COMPONENT_COLS, ["wh_smiles"], "generic"
    )
    warhead_rows = table[table["component_col"] == "wh_smiles"]
    # Enforcing the coarsest key zeroes every finer one too, so all three must read 0.
    assert (warhead_rows["leaking_rows"] == 0).all(), warhead_rows
    # The unconstrained columns are shared by every row here, so they must still show as leaking --
    # otherwise the report would be measuring nothing.
    assert (table[table["component_col"] == "e3_smiles"]["leaking_rows"] > 0).all()


def test_build_leak_groups_skips_absent_columns(ih):
    df = _frame([WARHEAD_A, WARHEAD_B])
    groups, summary = ih.build_leak_groups(df, ["no_such_col"], "generic")
    assert groups is None
    assert "not in the input CSV" in summary


# ── Duplicate-SMILES removal ──────────────────────────────────────────────────
#
# The input carries the same PROTAC written more than one way, so the duplicates only
# surface after canonicalization. These check the three properties the split depends on:
# one row per molecule, the survivor drawn at random rather than taken as the first
# occurrence, and the same seed giving the same choice.

#: One molecule, three spellings (aromatic/Kekule, atom order), plus a distinct second.
DUP_SPELLINGS = ["c1ccccc1O", "Oc1ccccc1", "OC1=CC=CC=C1"]
OTHER_MOL = "CCN"


def _dup_frame():
    """Three spellings of phenol tagged 0/1/2, then one unrelated molecule."""
    smiles = DUP_SPELLINGS + [OTHER_MOL]
    df = pd.DataFrame({"smiles": smiles, "tag": [0, 1, 2, 3]})
    df["_mol"] = [Chem.MolFromSmiles(s) for s in smiles]
    return df


def test_dedupe_keeps_one_row_per_canonical_smiles(ih):
    deduped, summary = ih.drop_duplicate_smiles(_dup_frame(), "_mol", seed=42)
    assert len(deduped) == 2
    # The surviving phenol can be any of the three; the unrelated molecule must survive.
    assert set(deduped["tag"]) & {0, 1, 2}
    assert 3 in set(deduped["tag"])
    assert "dropped 2 rows across 1 repeated SMILES" in summary
    assert "largest group: 3 copies" in summary


def test_dedupe_is_seed_reproducible_and_not_first_occurrence(ih):
    df = _dup_frame()
    first = ih.drop_duplicate_smiles(df, "_mol", seed=42)[0]["tag"].tolist()
    assert ih.drop_duplicate_smiles(df, "_mol", seed=42)[0]["tag"].tolist() == first
    # Over many seeds the survivor must vary across all three copies -- a keep="first"
    # implementation would return tag 0 every time.
    survivors = {
        ih.drop_duplicate_smiles(df, "_mol", seed=s)[0]["tag"].iloc[0] for s in range(50)
    }
    assert survivors == {0, 1, 2}


def test_dedupe_preserves_input_row_order(ih):
    """Only the choice of survivor may depend on the seed, never the output row order."""
    smiles = [OTHER_MOL, "c1ccccc1O", "CCCO", "Oc1ccccc1"]
    df = pd.DataFrame({"smiles": smiles, "tag": [0, 1, 2, 3]})
    df["_mol"] = [Chem.MolFromSmiles(s) for s in smiles]
    for seed in range(10):
        tags = ih.drop_duplicate_smiles(df, "_mol", seed=seed)[0]["tag"].tolist()
        assert tags == sorted(tags)
        # Both unique molecules survive; exactly one of the two phenol copies does.
        assert {0, 2}.issubset(tags)
        assert len(set(tags) & {1, 3}) == 1


def test_dedupe_no_duplicates_is_a_no_op(ih):
    smiles = [OTHER_MOL, "CCCO", "c1ccccc1O"]
    df = pd.DataFrame({"smiles": smiles, "tag": [0, 1, 2]})
    df["_mol"] = [Chem.MolFromSmiles(s) for s in smiles]
    deduped, summary = ih.drop_duplicate_smiles(df, "_mol", seed=42)
    assert deduped["tag"].tolist() == [0, 1, 2]
    assert "dropped 0 rows across 0 repeated SMILES." in summary
