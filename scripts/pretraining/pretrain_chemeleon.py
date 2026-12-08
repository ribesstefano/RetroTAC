"""
pretrain_chemeleon.py
─────────────────────
Continues CheMeleon's pretraining on the PROTAC pool built by
`scripts/pretraining/build_pretraining_pool.py`, then exports the adapted
backbone in the same format as the released `chemeleon_mp.pt` so it drops
straight into `gnn.chemeleon_weights` in `config/models_config*.yaml`.

Why this is label-free
----------------------
CheMeleon is not a masked-language or contrastive model: it was pretrained by
regressing a D-MPNN onto *classical molecular descriptors* of 1M PubChem
molecules, with a random fraction of the descriptor targets masked out of the
loss each step (Burns & Green, arXiv:2506.15792). The targets are therefore
computed from the molecule itself -- no measured property, no synthesizability
score, nothing from the labelled routes. Continuing that same objective on
PROTAC-like molecules is domain-adaptive pretraining, and it needs only SMILES.

Two deliberate departures from the original recipe:

1. **Descriptor set.** The paper uses Mordred (~1.6k descriptors). Here the
   targets are the repo's own RDKit descriptor block
   (`retrotac.descriptor_names.DESCRIPTOR_NAMES`, 208 descriptors, computed by
   `retrotac.chem_utils.compute_descriptors`) -- the same features the tabular
   surrogates consume. It keeps the objective in the same family while reusing
   repo code and avoiding a Mordred dependency, which is both unmaintained on
   current numpy and far too slow for 70-heavy-atom PROTACs. Because the
   released checkpoint ships *only* the message-passing encoder and not the
   pretraining head, the head has to be rebuilt from scratch either way, so a
   different target width costs nothing in transferable weights.

2. **Learning rate.** The default `--max-lr` is 1e-4, an order of magnitude
   below the from-scratch pretraining schedule, because the encoder starts
   already trained; a from-scratch-sized LR washes out what it learned.

Targets are winsorized at +/-`--winsorize` standard deviations after z-scoring
(as in the paper) and the loss masks out a random `--target-dropout` fraction of
them per step.

Usage
-----
    python scripts/pretraining/pretrain_chemeleon.py \\
        --pool-csv data/pretraining/pretraining_pool.csv \\
        --weights data/external/chemeleon_mp.pt \\
        --output data/external/chemeleon_mp_protac.pt \\
        --max-mols 50000 --max-epochs 20

Arguments:
    --pool-csv         Pretraining pool CSV (column --smiles-col).
    --smiles-col       SMILES column in the pool (default: "smiles").
    --weights          Pretrained CheMeleon backbone; downloaded from Zenodo if
                       absent.
    --output           Where to write the adapted backbone checkpoint.
    --max-mols         Subsample the pool to this many molecules.
    --val-frac         Fraction held out for early stopping.
    --max-epochs       Epoch cap.
    --patience         Early-stopping patience, in epochs.
    --batch-size       Molecules per step.
    --max-lr/--init-lr/--final-lr/--warmup-epochs
                       chemprop's Noam-style LR schedule.
    --target-dropout   Fraction of descriptor targets masked out per step.
    --winsorize        Clip z-scored targets at +/- this many SD.
    --ffn-hidden-dim/--ffn-n-layers/--dropout
                       Throwaway pretraining head.
    --device           "cpu", "mps", or "gpu".
    --n-jobs           Worker processes for descriptor computation.
    --cache-dir        Where to cache the descriptor target matrix.
    --seed             Global seed.
"""

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from chemprop import data as cpdata
from chemprop import featurizers
from chemprop import models as cpmodels
from chemprop import nn as cpnn
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch import Tensor

from retrotac.chem_utils import compute_descriptors, papply, sanitize_matrix, smiles_to_mol
from retrotac.descriptor_names import DESCRIPTOR_NAMES

logger = logging.getLogger(__name__)

#: Released CheMeleon encoder weights (same URL as CONTRIBUTING.md's setup step).
CHEMELEON_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"


class RandomDropoutMSE(cpnn.metrics.MSE):
    """MSE over descriptor targets with a random fraction masked out each step.

    This is CheMeleon's pretraining loss: masking a different random subset of
    the descriptor targets on every step stops the network from memorizing the
    full descriptor vector of any one molecule and forces it to encode features
    that predict *any* descriptor, which is what makes the encoder transferable.

    The random mask is combined with chemprop's own validity mask by AND, so a
    target that is NaN for a molecule stays excluded regardless.

    Masking applies in training mode only. chemprop logs ``val_loss`` from this
    same criterion object (``MPNN.metrics[-1]`` is the criterion), so leaving the
    mask on during validation would make the number early stopping watches a
    different random subset every epoch; in eval mode this is therefore a plain
    MSE over all valid targets.
    """

    def __init__(self, target_dropout: float = 0.30, **kwargs):
        """Store the masking rate.

        Args:
            target_dropout: Fraction of targets dropped from the loss per step.
            **kwargs: Forwarded to ``chemprop.nn.metrics.MSE``.
        """
        super().__init__(**kwargs)
        self.target_dropout = target_dropout

    def update(
        self,
        preds: Tensor,
        targets: Tensor,
        mask: Optional[Tensor] = None,
        *args,
        **kwargs,
    ) -> None:
        """Mask a random subset of targets, then accumulate MSE as usual.

        Args:
            preds: Predictions, shape [batch, n_tasks].
            targets: Descriptor targets, shape [batch, n_tasks].
            mask: Validity mask, shape [batch, n_tasks]; True where the target
                should count. Narrowed by the random mask in training mode only.
            *args: Forwarded to ``MSE.update``.
            **kwargs: Forwarded to ``MSE.update``.
        """
        if self.training:
            keep = torch.rand_like(targets) > self.target_dropout
            mask = keep if mask is None else (mask & keep)
        super().update(preds, targets, mask, *args, **kwargs)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--pool-csv", default="data/pretraining/pretraining_pool.csv")
    p.add_argument("--smiles-col", default="smiles")
    p.add_argument("--weights", default="data/external/chemeleon_mp.pt")
    p.add_argument("--output", default="data/external/chemeleon_mp_protac.pt")
    p.add_argument("--max-mols", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-lr", type=float, default=1e-4)
    p.add_argument("--init-lr", type=float, default=1e-5)
    p.add_argument("--final-lr", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--target-dropout", type=float, default=0.30)
    p.add_argument("--winsorize", type=float, default=6.0)
    p.add_argument("--ffn-hidden-dim", type=int, default=2048)
    p.add_argument("--ffn-n-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "gpu"))
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--cache-dir", default="data/pretraining/cache")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def descriptor_row(smiles: str) -> np.ndarray:
    """Compute the RDKit descriptor vector for one standardized SMILES.

    Module-level (not a closure) so ``papply`` can ship it to worker processes.

    Args:
        smiles: Standardized SMILES string.

    Returns:
        Float32 array of length ``len(DESCRIPTOR_NAMES)``; all-NaN if the SMILES
        does not parse.
    """
    return compute_descriptors(smiles_to_mol(smiles))


def descriptor_targets(
    smiles: pd.Series, cache_path: Path, n_jobs: int
) -> np.ndarray:
    """Compute (or load) the descriptor target matrix for a pool.

    Descriptors over 70-heavy-atom PROTACs cost ~50 ms each, so the matrix is
    cached against the exact molecule list it was computed from -- a rerun with
    different training hyper-parameters then starts immediately.

    Args:
        smiles: Standardized pool SMILES.
        cache_path: ``.npz`` path to read from / write to.
        n_jobs: Worker processes passed to ``papply``.

    Returns:
        Float32 array of shape [len(smiles), len(DESCRIPTOR_NAMES)].
    """
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if np.array_equal(cached["smiles"], smiles.to_numpy()):
            logger.info("descriptor cache hit: %s", cache_path)
            return cached["X"]
        logger.info("descriptor cache stale (different molecules), recomputing")

    rows = papply(smiles, descriptor_row, "Computing descriptor targets", n_jobs=n_jobs)
    X = sanitize_matrix(np.vstack(rows.to_numpy()))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, smiles=smiles.to_numpy())
    logger.info("wrote descriptor cache %s", cache_path)
    return X


def scale_targets(
    X_train: np.ndarray, X_val: np.ndarray, winsorize: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score and winsorize descriptor targets, dropping degenerate columns.

    Descriptor scales span many orders of magnitude, so an unscaled MSE would be
    dominated by a handful of large-valued descriptors. Winsorizing after
    z-scoring bounds the long tails RDKit descriptors have on PROTAC-sized
    molecules without discarding the molecules that produce them -- the same
    treatment the CheMeleon paper applies to its Mordred targets.

    Columns that are constant (or all-NaN) across the training set carry no
    signal and would z-score to NaN, so they are dropped from both splits.

    Args:
        X_train: Training descriptor matrix.
        X_val: Validation descriptor matrix.
        winsorize: Clip limit in standard deviations.

    Returns:
        Tuple of (scaled train matrix, scaled val matrix, boolean column mask
        marking which of ``DESCRIPTOR_NAMES`` were kept).
    """
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0)
    keep = np.isfinite(mean) & np.isfinite(std) & (std > 0)

    def _scale(X: np.ndarray) -> np.ndarray:
        Z = (X[:, keep] - mean[keep]) / std[keep]
        return np.clip(Z, -winsorize, winsorize).astype(np.float32)

    return _scale(X_train), _scale(X_val), keep


def load_backbone(weights: Path, device: str) -> Tuple[cpnn.BondMessagePassing, dict]:
    """Load the pretrained CheMeleon encoder, downloading it if missing.

    Args:
        weights: Local checkpoint path.
        device: Torch map location.

    Returns:
        Tuple of (encoder, its ``hyper_parameters`` dict — needed again to write
        the adapted checkpoint back out in the same format).
    """
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading CheMeleon weights -> %s", weights)
        urlretrieve(CHEMELEON_URL, weights)

    ckpt = torch.load(weights, weights_only=True, map_location=torch.device(device))
    mp = cpnn.BondMessagePassing(**ckpt["hyper_parameters"])
    mp.load_state_dict(ckpt["state_dict"])
    logger.info(
        "loaded CheMeleon backbone from %s (output_dim=%d)", weights, mp.output_dim
    )
    return mp, ckpt["hyper_parameters"]


def main() -> None:
    """Continue CheMeleon's pretraining on the pool and export the backbone."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    pool = pd.read_csv(args.pool_csv, usecols=[args.smiles_col])
    pool = pool.dropna(subset=[args.smiles_col]).drop_duplicates(subset=[args.smiles_col])
    if args.max_mols is not None and len(pool) > args.max_mols:
        pool = pool.sample(n=args.max_mols, random_state=args.seed)
    smiles = pool[args.smiles_col].reset_index(drop=True)
    logger.info("pool: %d molecules", len(smiles))

    cache_name = f"{Path(args.pool_csv).stem}_desc_n{len(smiles)}_s{args.seed}.npz"
    X = descriptor_targets(smiles, Path(args.cache_dir) / cache_name, args.n_jobs)

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(smiles))
    n_val = max(1, int(args.val_frac * len(smiles)))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    Y_train, Y_val, keep = scale_targets(X[train_idx], X[val_idx], args.winsorize)
    n_tasks = int(keep.sum())
    logger.info(
        "targets: %d/%d descriptors kept, winsorized at +/-%g SD; %d train / %d val",
        n_tasks,
        len(DESCRIPTOR_NAMES),
        args.winsorize,
        len(train_idx),
        len(val_idx),
    )

    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    def _dataset(rows: np.ndarray, Y: np.ndarray) -> cpdata.MoleculeDataset:
        return cpdata.MoleculeDataset(
            [
                cpdata.MoleculeDatapoint.from_smi(smiles[i], y)
                for i, y in zip(rows, Y)
            ],
            featurizer,
        )

    # Targets are already scaled above, so chemprop's own normalize_targets is
    # deliberately not called; the pretraining head is discarded afterwards, so
    # no inverse transform is needed either.
    train_loader = cpdata.build_dataloader(
        _dataset(train_idx, Y_train), batch_size=args.batch_size, num_workers=0
    )
    val_loader = cpdata.build_dataloader(
        _dataset(val_idx, Y_val),
        batch_size=args.batch_size,
        num_workers=0,
        shuffle=False,
    )

    mp, mp_hparams = load_backbone(Path(args.weights), args.device)
    ffn = cpnn.RegressionFFN(
        n_tasks=n_tasks,
        input_dim=mp.output_dim,
        hidden_dim=args.ffn_hidden_dim,
        n_layers=args.ffn_n_layers,
        dropout=args.dropout,
        criterion=RandomDropoutMSE(target_dropout=args.target_dropout),
    )
    mpnn = cpmodels.MPNN(
        mp,
        cpnn.MeanAggregation(),
        ffn,
        metrics=[cpnn.metrics.RMSE()],
        warmup_epochs=args.warmup_epochs,
        init_lr=args.init_lr,
        max_lr=args.max_lr,
        final_lr=args.final_lr,
    )

    tmpdir = tempfile.mkdtemp()
    ckpt_cb = ModelCheckpoint(
        dirpath=tmpdir, monitor="val_loss", mode="min", save_top_k=1, filename="best"
    )
    early = EarlyStopping(monitor="val_loss", patience=args.patience, mode="min")
    trainer = pl.Trainer(
        accelerator=args.device,
        devices=1,
        max_epochs=args.max_epochs,
        logger=False,
        enable_checkpointing=True,
        enable_progress_bar=True,
        callbacks=[early, ckpt_cb],
    )
    trainer.fit(mpnn, train_loader, val_loader)

    if ckpt_cb.best_model_path:
        mpnn = cpmodels.MPNN.load_from_checkpoint(ckpt_cb.best_model_path)
        logger.info("restored best-val epoch from %s", ckpt_cb.best_model_path)

    # Export only the encoder, in the released checkpoint's format, so it can be
    # swapped in wherever `chemeleon_mp.pt` is used today.
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "hyper_parameters": mp_hparams,
            "state_dict": mpnn.message_passing.state_dict(),
        },
        out,
    )
    logger.info("wrote adapted backbone %s", out)

    best = float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None
    meta = {
        "pool_csv": args.pool_csv,
        "n_molecules": int(len(smiles)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_descriptor_targets": n_tasks,
        "descriptor_names": [n for n, k in zip(DESCRIPTOR_NAMES, keep) if k],
        "source_weights": str(args.weights),
        "epochs_run": int(trainer.current_epoch),
        "best_val_loss": best,
        "hparams": {
            k: getattr(args, k)
            for k in (
                "max_epochs",
                "patience",
                "batch_size",
                "max_lr",
                "init_lr",
                "final_lr",
                "warmup_epochs",
                "target_dropout",
                "winsorize",
                "ffn_hidden_dim",
                "ffn_n_layers",
                "dropout",
                "seed",
            )
        },
    }
    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2))
    logger.info("wrote run metadata %s (best val_loss=%s)", meta_path, best)


if __name__ == "__main__":
    main()
