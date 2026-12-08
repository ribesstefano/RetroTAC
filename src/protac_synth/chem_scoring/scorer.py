"""Unified per-molecule scoring: dispatches to `rule_based.py`, `scscore.py`,
and `rascore.py` according to a `ScoringConfig`, producing one flat dict of
columns per SMILES.

This is the single call site used by both
`scripts/chem_mol_scoring/molecule_scores.py` and
`scripts/chem_route_scoring/route_scores.py`, so both CLIs always compute
exactly the same columns for the same `config/scoring_config.toml`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from protac_synth.chem_scoring import rule_based
from protac_synth.chem_scoring.config import ScoringConfig
from protac_synth.chem_scoring.rascore import RAScorer, load_rascorer
from protac_synth.chem_scoring.scscore import SCScorer, load_scscorer

logger = logging.getLogger(__name__)


def build_scscorer(config: ScoringConfig, project_root: Path) -> Optional[SCScorer]:
    """Construct the (optional) SCScorer once, ahead of a batch of molecules.

    Args:
        config: Scoring configuration; `config.scscore.enabled` gates this.
        project_root: Root used to resolve a relative `weights_path`.

    Returns:
        A restored SCScorer, or None if disabled in config or weights are
        missing on disk (see `scscore.load_scscorer`).
    """
    if not config.scscore.enabled:
        return None
    weights_path = Path(config.scscore.weights_path)
    if not weights_path.is_absolute():
        weights_path = project_root / weights_path
    return load_scscorer(
        weights_path,
        fp_radius=config.scscore.fp_radius,
        fp_length=config.scscore.fp_length,
        score_scale=config.scscore.score_scale,
    )


def build_rascorer(config: ScoringConfig, project_root: Path) -> Optional[RAScorer]:
    """Construct the (optional) RAScorer once, ahead of a batch of molecules.

    Args:
        config: Scoring configuration; `config.rascore.enabled` gates this.
        project_root: Root used to resolve a relative `model_path`.

    Returns:
        A restored RAScorer, or None if disabled in config or the converted
        model is missing on disk (see `rascore.load_rascorer`).
    """
    if not config.rascore.enabled:
        return None
    model_path = Path(config.rascore.model_path)
    if not model_path.is_absolute():
        model_path = project_root / model_path
    return load_rascorer(model_path, fp_radius=config.rascore.fp_radius, fp_length=config.rascore.fp_length)


def score_smiles(smiles: str, config: ScoringConfig, scscorer: Optional[SCScorer] = None,
                 rascorer: Optional[RAScorer] = None) -> Dict[str, Any]:
    """Compute every enabled score for one SMILES.

    Args:
        smiles: Input SMILES string (unparseable or empty -> all-None row).
        config: Which scores are enabled and their hyperparameters.
        scscorer: Pre-restored SCScorer (build once via `build_scscorer` and
            reuse across a batch); pass None to skip SCScore even if enabled.
        rascorer: Pre-restored RAScorer (build once via `build_rascorer` and
            reuse across a batch); pass None to skip RAscore even if enabled.

    Returns:
        Flat dict with keys among `sa_score`, `np_score`, `qed`,
        `desc_<name>` per configured descriptor, `scscore`, and `rascore`. A
        scorer disabled in `config` is simply absent from the dict (not
        None), so callers can distinguish "not requested" from "requested
        but failed on this particular molecule".
    """
    out: Dict[str, Any] = {}
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None

    if config.sa_score.enabled:
        out["sa_score"] = rule_based.sa_score(mol) if mol is not None else None
    if config.np_score.enabled:
        out["np_score"] = rule_based.np_score(mol) if mol is not None else None
    if config.qed.enabled:
        out["qed"] = rule_based.qed_score(mol) if mol is not None else None
    if config.descriptors.enabled:
        names = config.descriptors.names
        desc = rule_based.compute_descriptors(mol, names) if mol is not None else {n: None for n in names}
        out.update({f"desc_{name}": value for name, value in desc.items()})
    if config.scscore.enabled:
        out["scscore"] = scscorer.score_mol(mol) if (scscorer is not None and mol is not None) else None
    if config.rascore.enabled:
        out["rascore"] = rascorer.score_mol(mol) if (rascorer is not None and mol is not None) else None

    return out


def score_smiles_batch(smiles_list: List[Any], config: ScoringConfig, project_root: Path,
                       desc: str = "scoring molecules") -> pd.DataFrame:
    """Score many SMILES, deduplicating so a repeated molecule is scored once.

    Building blocks and intermediates recur heavily across routes, so this
    matters for `route_scores.py` in particular.

    Args:
        smiles_list: SMILES in the order results should be returned; may
            contain non-string/NaN entries (mapped to an all-None row).
        config: Which scores are enabled and their hyperparameters.
        project_root: Root used to resolve relative SCScore/RAscore model paths.
        desc: tqdm progress-bar label.

    Returns:
        DataFrame with one row per element of `smiles_list`, same order,
        duplicates included; columns as returned by `score_smiles`.
    """
    scscorer = build_scscorer(config, project_root)
    rascorer = build_rascorer(config, project_root)
    unique_smiles = sorted({s for s in smiles_list if isinstance(s, str) and s.strip()})

    # rascore is computed in one batched XGBoost call below, not inside this
    # per-molecule loop (rascorer=None here): a DMatrix per single-molecule
    # predict() call has fixed overhead that dominates at this model's
    # depth/tree count -- see RAScorer.score_mols's docstring (~400x slower
    # one at a time). scscore/rule-based scores have no such penalty.
    cache: Dict[str, Dict[str, Any]] = {}
    for smi in tqdm(unique_smiles, desc=desc):
        cache[smi] = score_smiles(smi, config, scscorer=scscorer, rascorer=None)

    if config.rascore.enabled:
        if rascorer is not None and unique_smiles:
            mols = [Chem.MolFromSmiles(smi) for smi in unique_smiles]
            for smi, value in zip(unique_smiles, rascorer.score_mols(mols)):
                cache[smi]["rascore"] = value
        else:
            for smi in unique_smiles:
                cache[smi]["rascore"] = None

    missing_row = score_smiles("", config, scscorer=scscorer, rascorer=None)
    if config.rascore.enabled:
        missing_row["rascore"] = None
    rows = [cache.get(smi, missing_row) for smi in smiles_list]
    return pd.DataFrame(rows)
