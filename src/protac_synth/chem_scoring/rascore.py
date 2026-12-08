"""RAscore: a learned retrosynthetic-accessibility classifier.

AI-based, like `scscore.py` -- lives under the TOML's `[ai_based.*]` section.

Loads the pretrained XGBoost classifier from Thakkar et al., "Retrosynthetic
Accessibility Score (RAscore) -- Rapid Machine Learned Synthesizability
Classification from AI Driven Retrosynthetic Planning", Chem. Sci. 2021
(https://doi.org/10.1039/D0SC05401A) -- https://github.com/reymond-group/RAscore
(MIT licence). The model was trained on ~200k ChEMBL compounds labelled by
whether AiZynthFinder found a route to purchasable building blocks, so unlike
SA/NP score or SCScore (which proxy "complexity"), RAscore is trained on
exactly the kind of solved/unsolved outcome this project's own AiZynthFinder
pipeline produces -- making it, in principle, the most directly comparable
external score to `route_hac_weighted_score` in this repo.

Uses XGBoost's native model format, not the original pickle: the pretrained
`.pkl` was written with xgboost==1.0.2 (2020) and no longer unpickles under
this project's pinned xgboost>=2.0. `scripts/chem_mol_scoring/convert_rascore_model.py`
performs that one-time conversion; this module only ever loads the result.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)


class RAScorer:
    """Pretrained RAscore XGBoost classifier: counted ECFP6 fingerprint in,
    P(AiZynthFinder-style retrosynthesis would solve this molecule) out."""

    def __init__(self, fp_radius: int = 3, fp_length: int = 2048):
        self.fp_radius = fp_radius
        self.fp_length = fp_length
        self._booster: Optional[xgb.Booster] = None

    def restore(self, model_path: Path) -> "RAScorer":
        """Load the converted native-format model (see module docstring).

        Args:
            model_path: Path to a model produced by
                `scripts/chem_mol_scoring/convert_rascore_model.py`.

        Returns:
            self, so construction and restoration can be chained.

        Raises:
            FileNotFoundError: If `model_path` does not exist.
        """
        if not model_path.exists():
            raise FileNotFoundError(f"RAscore model not found: {model_path}")
        self._booster = xgb.Booster()
        self._booster.load_model(str(model_path))
        return self

    def _mol_to_fp(self, mol: Chem.Mol) -> np.ndarray:
        # Counted (not binary), useFeatures=False, radius=3 ("ECFP6") -- must
        # match the original RAscore featurization exactly (see
        # convert_rascore_model.py's docstring); a different radius or
        # count-vs-bit choice would silently shift every score, not raise.
        fp = AllChem.GetMorganFingerprint(mol, self.fp_radius, useCounts=True, useFeatures=False)
        arr = np.zeros((self.fp_length,), dtype=np.int32)
        for idx, count in fp.GetNonzeroElements().items():
            arr[idx % self.fp_length] += int(count)
        return arr

    def score_mols(self, mols: List[Optional[Chem.Mol]]) -> List[Optional[float]]:
        """Score many RDKit Mols in one batched XGBoost call.

        Batching matters a lot here: a `DMatrix` per single-row `predict()`
        call has fixed overhead that dominates at this model's depth/tree
        count (measured ~165 ms/molecule one at a time vs. ~0.4 ms/molecule
        batched -- over 400x). Prefer this over repeated `score_mol` calls
        whenever scoring more than a handful of molecules.

        Args:
            mols: RDKit Mols, in any order; None entries map to None.

        Returns:
            One score per input mol (None where the mol is None or the model
            has not been restored), same order and length as `mols`.
        """
        if self._booster is None or not mols:
            return [None] * len(mols)
        valid_idx = [i for i, m in enumerate(mols) if m is not None]
        if not valid_idx:
            return [None] * len(mols)
        fps = np.stack([self._mol_to_fp(mols[i]) for i in valid_idx])
        preds = self._booster.predict(xgb.DMatrix(fps))
        out: List[Optional[float]] = [None] * len(mols)
        for i, pred in zip(valid_idx, preds):
            out[i] = float(pred)
        return out

    def score_mol(self, mol: Optional[Chem.Mol]) -> Optional[float]:
        """Score one RDKit Mol -- see `score_mols` for scoring many at once.

        Args:
            mol: RDKit Mol, or None.

        Returns:
            Probability in [0, 1] that AiZynthFinder-style retrosynthesis
            solves this molecule; HIGH = more retrosynthetically accessible
            (opposite direction from sa_score/scscore). None if the model has
            not been restored or `mol` is None.
        """
        return self.score_mols([mol])[0]

    def score_smiles(self, smiles: str) -> Optional[float]:
        """Score one SMILES string; see `score_mol`."""
        if not smiles:
            return None
        return self.score_mol(Chem.MolFromSmiles(smiles))


def load_rascorer(model_path: Path, fp_radius: int = 3, fp_length: int = 2048) -> Optional[RAScorer]:
    """Build and restore an `RAScorer`, degrading to None if the model is absent.

    Args:
        model_path: Path to the converted native-format model.
        fp_radius: Morgan fingerprint radius; must match the trained model (default 3).
        fp_length: Folded fingerprint length; must match the trained model (default 2048).

    Returns:
        A restored RAScorer, or None (with a single warning logged) if
        `model_path` does not exist -- callers should treat this the same as
        "rascore disabled" rather than let a missing conversion crash a run.
    """
    if not model_path.exists():
        logger.warning(
            "RAscore model not found at %s -- rascore will be null. "
            "Run scripts/chem_mol_scoring/convert_rascore_model.py first.",
            model_path)
        return None
    return RAScorer(fp_radius=fp_radius, fp_length=fp_length).restore(model_path)
