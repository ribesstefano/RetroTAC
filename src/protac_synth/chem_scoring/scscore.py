"""SCScore: a learned synthetic-complexity score.

Unlike `rule_based.py`'s fragment-contribution SA/NP scores, this is a small
neural network trained on reaction precedent, which is why it lives under the
TOML's `[ai_based.*]` section rather than `[rule_based.*]`.

Numpy-only port of the inference path in Coley et al., "SCScore: Synthetic
Complexity Learned from a Reaction Corpus", J. Chem. Inf. Model. 58:252-261
(2018) -- https://github.com/connorcoley/scscore (MIT licence). Only
`standalone_model_numpy.py`'s forward pass is ported (the model is a plain
feed-forward net; no TensorFlow needed at inference time). The model was
trained on ~12M Reaxys reactions so that, for a real reaction, the product's
fingerprint scores higher than the reactants' -- so the learned score is a
proxy for "how many synthetic steps away from simple starting materials".

Pretrained weights are NOT vendored in this repo (see `.gitignore`'s
`data/external/`); fetch them once from the GitHub repo above into
`data/external/scscore/` -- see scripts/chem_mol_scoring/README.md.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)


class SCScorer:
    """Pretrained SCScore MLP: Morgan fingerprint in, complexity score out.

    Weights are a flat list of alternating (W, b) numpy arrays, applied with
    ReLU between layers and a sigmoid-plus-affine squash on the output so
    scores land in `(1, score_scale)`. Call `restore()` once (loading is not
    free -- it deserialises every layer) and reuse the instance across a batch.
    """

    def __init__(self, fp_radius: int = 2, fp_length: int = 1024, score_scale: float = 5.0):
        self.fp_radius = fp_radius
        self.fp_length = fp_length
        self.score_scale = score_scale
        self._weights: List[np.ndarray] = []
        self._is_count_fp = False
        self._restored = False

    def restore(self, weights_path: Path) -> "SCScorer":
        """Load pretrained weights from a `model.ckpt-*.as_numpy.json.gz` file.

        Args:
            weights_path: Path to the gzipped JSON weights, as published under
                `models/<variant>/` in the connorcoley/scscore repo.

        Returns:
            self, so construction and restoration can be chained.

        Raises:
            FileNotFoundError: If `weights_path` does not exist. Callers that
                want graceful degradation should check `weights_path.exists()`
                (or catch this) rather than let it propagate -- see
                `load_scscorer` below.
        """
        if not weights_path.exists():
            raise FileNotFoundError(f"SCScore weights not found: {weights_path}")
        with gzip.open(weights_path, "rt", encoding="utf-8") as fh:
            self._weights = [np.array(x) for x in json.load(fh)]
        # The "bool" weight variants were trained on a folded bit vector; the
        # "uint8"/"counts" variants were trained on folded fingerprint counts.
        # Getting this wrong silently shifts every score rather than raising,
        # so key off the filename exactly as the reference implementation does.
        name = weights_path.name
        self._is_count_fp = "uint8" in name or "counts" in name
        self._restored = True
        return self

    def _mol_to_fp(self, mol: Chem.Mol) -> np.ndarray:
        if self._is_count_fp:
            fp = AllChem.GetMorganFingerprint(mol, self.fp_radius, useChirality=True)
            folded = np.zeros((self.fp_length,), dtype=np.float32)
            for bit_id, count in fp.GetNonzeroElements().items():
                folded[bit_id % self.fp_length] += count
            return folded
        # Deliberately the legacy hashed-fingerprint call, NOT the newer
        # rdFingerprintGenerator API used elsewhere in this repo: the
        # pretrained weights were trained on THIS exact bit layout, and the
        # generator API hashes bits differently -- swapping it in would
        # silently degrade every score instead of raising.
        bitvect = AllChem.GetMorganFingerprintAsBitVect(
            mol, self.fp_radius, nBits=self.fp_length, useChirality=True)
        return np.array(bitvect, dtype=np.float32)

    def _apply(self, x: np.ndarray) -> float:
        n = len(self._weights)
        for i in range(0, n, 2):
            w, b = self._weights[i], self._weights[i + 1]
            x = np.matmul(x, w) + b
            if i < n - 2:
                x = x * (x > 0)  # ReLU on every layer but the last.
        sigmoid = 1.0 / (1.0 + np.exp(-x))
        result = 1 + (self.score_scale - 1) * sigmoid
        # The output layer leaves a shape-(1,) array, not a 0-d scalar;
        # `.item()` (unlike numpy>=2 `float()`) accepts either.
        return float(np.asarray(result).item())

    def score_mol(self, mol: Optional[Chem.Mol]) -> Optional[float]:
        """Score one RDKit Mol.

        Args:
            mol: RDKit Mol, or None.

        Returns:
            Score in `(1, score_scale)`, HIGH = more synthetically complex.
            None if the model has not been restored, `mol` is None, or the
            fingerprint is entirely empty (e.g. a single-atom fragment).
        """
        if not self._restored or mol is None:
            return None
        fp = self._mol_to_fp(mol)
        if fp.sum() == 0:
            return None
        return self._apply(fp)

    def score_smiles(self, smiles: str) -> Optional[float]:
        """Score one SMILES string; see `score_mol`."""
        if not smiles:
            return None
        return self.score_mol(Chem.MolFromSmiles(smiles))


def load_scscorer(weights_path: Path, fp_radius: int = 2, fp_length: int = 1024,
                  score_scale: float = 5.0) -> Optional[SCScorer]:
    """Build and restore an `SCScorer`, degrading to None if weights are absent.

    Args:
        weights_path: Path to the `.json.gz` pretrained weights.
        fp_radius: Morgan fingerprint radius; must match the weights variant.
        fp_length: Folded fingerprint length; must match the weights variant.
        score_scale: Output upper bound; must match training (default 5.0).

    Returns:
        A restored SCScorer, or None (with a single warning logged) if
        `weights_path` does not exist -- callers should treat this the same
        as "scscore disabled" rather than let a missing download crash a run.
    """
    if not weights_path.exists():
        logger.warning(
            "SCScore weights not found at %s -- scscore will be null. "
            "See scripts/chem_mol_scoring/README.md for how to fetch them.",
            weights_path)
        return None
    return SCScorer(fp_radius=fp_radius, fp_length=fp_length,
                    score_scale=score_scale).restore(weights_path)
