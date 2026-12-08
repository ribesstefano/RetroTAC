"""Rule-based (deterministic, no training data) molecule scores.

SA score and NP score are lazily imported from RDKit's own bundled Contrib
scripts rather than vendored here. The `rdkit` PyPI wheel (pinned in
pyproject.toml) ships `rdkit/Contrib/{SA_Score,NP_Score}/` as package data, so
this stays in lockstep with whichever rdkit version is installed and needs no
extra download. QED and the descriptor bundle use RDKit's core API directly.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, List, Optional

from rdkit import Chem
from rdkit.Chem import QED, Descriptors, rdMolDescriptors

logger = logging.getLogger(__name__)

# Standard RDKit descriptor bundle for `[rule_based.descriptors]`, keyed by
# the name used in scoring_config.toml and written out as `desc_<name>`.
DESCRIPTORS: Dict[str, Any] = {
    "MolWt": Descriptors.MolWt,
    "HeavyAtomCount": Descriptors.HeavyAtomCount,
    "TPSA": Descriptors.TPSA,
    "FractionCSP3": Descriptors.FractionCSP3,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "RingCount": Descriptors.RingCount,
    "NumAromaticRings": Descriptors.NumAromaticRings,
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "NumStereoCenters": rdMolDescriptors.CalcNumAtomStereoCenters,
    "NumSpiroAtoms": rdMolDescriptors.CalcNumSpiroAtoms,
    "NumBridgeheadAtoms": rdMolDescriptors.CalcNumBridgeheadAtoms,
    "BertzCT": Descriptors.BertzCT,
}

# Lazily-populated Contrib module handles. `None` = not yet attempted;
# `False` = attempted and failed (do not retry per-molecule -- that would
# re-raise and re-log for every single row of a large batch).
_sascorer: Any = None
_sascorer_failed = False
_npscorer: Any = None
_np_fscore: Any = None
_npscorer_failed = False


def _get_sascorer() -> Any:
    """Import RDKit's bundled Contrib/SA_Score/sascorer.py, once."""
    global _sascorer, _sascorer_failed
    if _sascorer is not None or _sascorer_failed:
        return _sascorer
    try:
        from rdkit.Chem import RDConfig
        sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        import sascorer  # Contrib script, not a real package -- path-injected above.
        _sascorer = sascorer
    except Exception:
        logger.warning(
            "SA score unavailable: could not import RDKit's bundled "
            "Contrib/SA_Score/sascorer.py; sa_score will be null.", exc_info=True)
        _sascorer_failed = True
    return _sascorer


def _get_npscorer() -> Any:
    """Import RDKit's bundled Contrib/NP_Score/npscorer.py and its fragment
    model, once (`readNPModel` unpickles a ~2MB file, so this is not repeated
    per molecule)."""
    global _npscorer, _np_fscore, _npscorer_failed
    if _npscorer is not None or _npscorer_failed:
        return _npscorer, _np_fscore
    try:
        from rdkit.Chem import RDConfig
        np_dir = os.path.join(RDConfig.RDContribDir, "NP_Score")
        if np_dir not in sys.path:
            sys.path.append(np_dir)
        import npscorer  # Contrib script, not a real package -- path-injected above.
        _npscorer = npscorer
        _np_fscore = npscorer.readNPModel()
    except Exception:
        logger.warning(
            "NP score unavailable: could not import/initialise RDKit's bundled "
            "Contrib/NP_Score/npscorer.py; np_score will be null.", exc_info=True)
        _npscorer_failed = True
    return _npscorer, _np_fscore


def sa_score(mol: Chem.Mol) -> Optional[float]:
    """Synthetic Accessibility score (Ertl & Schuffenhauer, J. Cheminform. 1:8, 2009).

    Fragment-contribution score plus a complexity penalty (ring/stereo/size).

    Args:
        mol: RDKit Mol; must not be None.

    Returns:
        Score in ~[1, 10], LOW = easier to synthesize. None if RDKit's
        Contrib module could not be loaded.
    """
    sascorer = _get_sascorer()
    if sascorer is None:
        return None
    return float(sascorer.calculateScore(mol))


def np_score(mol: Chem.Mol) -> Optional[float]:
    """Natural Product-likeness score (Ertl, Roggo & Schuffenhauer, JCIM 48:68, 2008).

    Args:
        mol: RDKit Mol; must not be None.

    Returns:
        Score in ~[-5, 5], HIGH = more natural-product-like. None if RDKit's
        Contrib module could not be loaded.
    """
    npscorer, fscore = _get_npscorer()
    if npscorer is None:
        return None
    return float(npscorer.scoreMol(mol, fscore))


def qed_score(mol: Chem.Mol) -> Optional[float]:
    """Quantitative Estimate of Drug-likeness (Bickerton et al., Nat. Chem. 4:90, 2012).

    Args:
        mol: RDKit Mol; must not be None.

    Returns:
        Score in [0, 1], HIGH = more favourable drug-like property profile.
        None if QED raised (e.g. an atom type outside its parametrisation).
    """
    try:
        return float(QED.qed(mol))
    except Exception:
        return None


def compute_descriptors(mol: Chem.Mol, names: List[str]) -> Dict[str, Optional[float]]:
    """Compute a named subset of the standard RDKit descriptor bundle.

    Args:
        mol: RDKit Mol; must not be None.
        names: Descriptor names; must be keys of `DESCRIPTORS`. Unknown names
            are logged and skipped rather than raising.

    Returns:
        Dict keyed by descriptor name (unprefixed). A descriptor that raises
        on this particular molecule maps to None instead of aborting the rest.
    """
    out: Dict[str, Optional[float]] = {}
    for name in names:
        func = DESCRIPTORS.get(name)
        if func is None:
            logger.warning("Unknown descriptor %r requested in scoring_config.toml; skipping", name)
            continue
        try:
            out[name] = float(func(mol))
        except Exception:
            out[name] = None
    return out
