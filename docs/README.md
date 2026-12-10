# Reproducibility Guide

This guide covers reproducing the results reported in the RetroTAC paper, for readers rerunning the pipeline and reviewers verifying it.

## Running the Commands

Every command below is written against an Apptainer container, so nothing needs installing beyond the images:

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/<image>.sif <command>
```

`bind_live_repo.sh` mounts the live checkout over the image's baked-in copy, so local edits take effect without a rebuild. To run a step plainly instead, create the matching uv environment once, activate it, and drop the whole `apptainer exec ... .sif` prefix — the `<command>` itself is identical either way:

| Image | Equivalent environment |
|---|---|
| `inference.sif` | `uv sync` |
| `training.sif` | `uv sync --extra training` |
| `scoring.sif` | `uv sync --extra scoring` |

Each image also bakes in the `notebooks` extra for Jupyter, which none of the steps below need. Set the environment up once, and the deduplication step becomes:

```bash
uv sync --extra training && source .venv/bin/activate
python scripts/dataset/dedupe_routes.py --output data/routes/routes_scored_deduped.csv data/routes/routes_scored.csv
```

Two steps have no plain equivalent. The per-molecule scoring under [Get Synthesizability Scores](#get-synthesizability-scores) is invoked with `apptainer run` rather than `exec`, which routes to a *second* environment inside the same image — Python 3.10 with TensorFlow 2.8, torch 2.0, and dgl 2.1, as the SA/SC/RA/SYBA/GASA/FS scorers require. Running it outside the container means building that stack by hand, following [retro_scores/README.md](../retro_scores/README.md). Separately, `apptainer/deeppsa.sif` wraps the third-party DeepPSA model and has no uv profile at all.

Either way, the GPU steps still need a SLURM allocation, plus `--nv` when containerized: XGBoost's `.fit()` fails on the login node, whose GPU is in `compute_mode=Prohibited`.

## Artifacts

The archives under [release/](../release/) carry every input, intermediate, metric, and final model that the steps below produce, so any one stage can be verified without rerunning the stages before it.

| Archive | Size | Unpacks to | Contents |
|---|---|---|---|
| `retrotac_results.tar.gz` | 11.7 MiB | 31 MiB, 457 files | `outputs/` — per-fold metrics, best hyperparameters, Optuna trial tables and studies, ensemble results, scaffold analysis, appendix tables, paper figures |
| `retrotac_data.tar.gz` | 18.8 MiB | 169 MiB, 25 files | `data/` — routes, PROTAC-Splitter splits, every scored and deduplicated CSV, the development and held-out splits, DeepPSA comparison inputs, negative-data buckets |
| `retrotac_checkpoints.tar.gz` | 3.4 MiB | 9 MiB, 4 files | `outputs/models/` — the final XGBoost and MLP refits |
| `gnn_20260828_182305_final.ckpt.gz` | 90.7 MiB | 105.8 MiB | The final GNN refit |

Verify the checksums and unpack from the repository root, restoring the `data/` and `outputs/` trees in place:

```bash
(cd release && sha256sum -c <(grep '^[0-9a-f]\{64\}' MANIFEST.txt))

for f in release/*.tar.gz; do tar xzf "$f"; done

gunzip -kc release/gnn_20260828_182305_final.ckpt.gz \
    > outputs/models/gnn_20260828_182305/gnn_20260828_182305_final.ckpt
```

Each tarball restores its members at their original `data/` and `outputs/` paths, so every command below finds its inputs unchanged. `release/MANIFEST.txt` lists each member with its size, alongside the SHA-256 of each archive.

What's left out, to keep the download proportionate to what the guide needs:

- The 2.9 GB of per-fold model weights under `outputs/cv/`. Only their metrics ship, and those are all the evaluation and ranking steps read.
- `outputs/feature_cache_routes`, rebuilt by the `--precompute` step under [Training](#training).
- The enumerated screening library and its full prediction dump. The per-bucket slices that the negative-data analysis actually reads are included.

Rebuild the archives after regenerating any artifact, rewriting all four plus `MANIFEST.txt` under `release/`:

```bash
python scripts/release/make_artifacts.py            # writes release/ and MANIFEST.txt
python scripts/release/make_artifacts.py --dry-run  # resolve and size members, write nothing
```

The output is deterministic: rebuilding from unchanged inputs produces byte-identical archives, so re-running the script adds no new blobs to the repository.

## Reproducing

### Create Containers

See [apptainer/README.md](../apptainer/README.md) for instructions on building the containers.

### Get Synthesizability Scores

Score every molecule with the six per-molecule metrics (SA, SC, RA, SYBA, GASA, FS), raw and scaled. Produces `data/retro_scoring/routes_mol_scored.csv`.

```bash
apptainer run --nv --writable-tmpfs $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
        data/routes/routes.csv \
        data/retro_scoring/routes_mol_scored.csv \
        --smiles-col molecule
```

Score each retrosynthesis route on depth and fragment balance — the composite target the surrogate learns. Produces `data/routes/routes_scored.csv`, adding the `synthesizability` label and the `struct_*` terms behind it.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
    python retro_scores/route_scores/route_tree_score.py \
        --input data/routes/routes.csv \
        --output data/routes/routes_scored.csv \
        --config config/route_scoring.yaml \
        --route-col route \
        --resolved-col resolved \
        --smiles-col molecule
```

Analyze the distribution of the scores:

```bash
# the balance analysis (~20 s over both splits)
.venv/bin/python scripts/score_analysis/balance_examples.py --variants

# the scorer's report, carrying the ceiling statistics
.venv/bin/python retro_scores/route_scores/route_tree_score.py \
    --input data/sets/routes_train_val.csv data/sets/routes_test.csv \
    --output-dir outputs/route_score_analysis --report
```

### Remove Duplicates

Collapse repeated molecules down to one row each, over the scored routes and both splits. Each call writes a `*_deduped.csv` beside its input.

Duplicates are keyed on **canonical SMILES**, so a molecule written two ways still counts as one, and the surviving copy is drawn **uniformly at random** with `--seed` (default 42). The random draw is the unbiased choice: keeping the best of N independent searches makes a molecule's label a function of how many times it happened to be searched, so heavily-rerun molecules drift upward and the label stops being comparable across the dataset. Pass `--strategy best` for the original rule (resolved route first, then highest `--target-col`) when reproducing a pre-2026-12-10 run. Either way the script prints both rules' target means, so the size of the bias is on the record.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/dedupe_routes.py \
    --output data/routes/routes_scored_deduped.csv \
    data/routes/routes_scored.csv

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/dedupe_routes.py \
    --output data/sets/routes_train_val_deduped.csv \
    data/sets/routes_train_val.csv

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/dedupe_routes.py \
    --output data/sets/routes_test_deduped.csv \
    data/sets/routes_test.csv
```

### Add Component Splits

Attach each PROTAC's warhead, linker, and E3 components from the PROTAC-Splitter output, producing `data/routes/routes_scored_with_components.csv`. Those component columns are what the $\eta^2$ leakage analysis below groups on, and what the held-out split's leak groups are built from.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
  python scripts/dataset/add_component_splits.py data/routes/routes_scored_deduped.csv \
  data/tack/tack_smiles_split.csv \
  --output data/routes/routes_scored_with_components.csv
```

`data/routes/routes_scored_with_components_chemprop.csv` — the component assignment the current split is built from — is **not** reproduced by that command. It is a hybrid: ~3,000 molecules come from the PROTAC-Splitter ChemProp classifier (`/Users/ribes/phd/PROTAC-Splitter/outputs/predictions_chemprop.csv`), the rest from `tack_smiles_split.csv` and at least one further source. Its provenance is not recorded anywhere in this repo.

So when only the *choice of route per molecule* changes and the molecule set does not — as after a re-deduplication — inherit that assignment rather than re-deriving it, which keeps the leak groups, and hence the split, comparable:

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
  python scripts/dataset/add_component_splits.py \
  data/routes/routes_scored_deduped.csv \
  data/routes/routes_scored_with_components_chemprop.csv \
  --split-smiles-col smiles \
  --component-cols wh_smiles linker_smiles e3_smiles \
  --output data/routes/routes_scored_deduped_with_components.csv
```

### Isolate Held-Out Set

Cluster the dataset by Butina similarity and split off a held-out test set at the adaptive cutoff. Writes `routes_train_val.csv`, `routes_test.csv`, `adaptive_cluster_metrics.csv`, and a split report into `data/sets/`, alongside example-molecule figures.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
  python scripts/dataset/isolate_heldout.py data/routes/routes_scored_deduped_with_components.csv \
  --method adaptive \
  --output-dir data/sets/ \
  --make-figures --n-figure-mols 20
```

This step also drops duplicate canonical SMILES itself, with the same seeded random draw, as a guard — nothing else between here and the split checks. On an input already through `dedupe_routes.py` it reports dropping 0 rows; the line goes into `heldout_split_report.txt` either way. `--no-dedupe` turns it off.

### Check Scaffold Leakage

If we use a standard random split or a whole-molecule scaffold split (which often degenerates into random splits for large PROTACs), identical warhead scaffolds will appear in both the training and test sets. The model will not learn the underlying physical or topological rules of synthesizability; it will simply memorize a lookup table (e.g., "If I detect this warhead scaffold, predict 3.8").

By calculating $\eta^2$ for the warhead, linker, and E3 separately, we identify which sub-space is leaking the most label information. We must then use that highest-$\eta^2$ sub-component to define our cross-validation folds, forcing the model to demonstrate true zero-shot generalization (scaffold hopping) on that specific substructure rather than exploiting statistical correlations in the training data.

- If $\eta^2 = 0$: The group means are identical to the grand mean. Knowing the scaffold tells us absolutely nothing about the synthesizability score. The variance is driven entirely by something else (e.g., functional group decorations that were stripped away by the scaffold generation).
- If $\eta^2 = 1$: The variance within any given group is zero. Every single PROTAC that shares a specific warhead scaffold has the exact same synthesizability score. The scaffold deterministically drives the label.

We use $\eta^2$ because it is the mathematically correct metric for quantifying the association between an unordered categorical independent variable (a scaffold string like "c1ccccc1") and a continuous dependent variable (a numerical synthesizability score).

Compute $\eta^2$ for each component key and each combination of keys, against all three targets. Writes one row per (target, key) pair into `outputs/scaffold_analysis/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
  python scripts/dataset/scaffold_analysis.py \
  data/sets/routes_train_val.csv \
  --combos all --combo-keys warhead linker e3 --combo-mode both \
  --targets synthesizability sa_score struct_n_steps \
  --output-dir outputs/scaffold_analysis
```

Combinations are now measured rather than assumed, and neither helps — product keys leak more, union keys percolate. Warhead grouping remains the best feasible point: 0% warhead leakage, 3,341 groups, largest 2.5% of data, and it closes the highest-η² channel (0.58–0.86). The residual 78% linker / 92% E3 leakage is not fixable on this dataset without discarding most of it, so we report it as a stated limitation.

The combination warhead&e3's near-zero $\eta^2$ is itself informative: it says that once we remove warhead and E3 identity, almost none of the label variance survives. That is a strong statement about what our targets are actually measuring.

### Training

See below for a visualization of the training pipeline.

The GNN backend needs the pretrained Chemeleon weights, downloaded once into `data/external/`
(gitignored) and pointed to by `gnn.chemeleon_weights` in `config/models_config_routes.yaml`:

```bash
wget -P data/external https://zenodo.org/records/15460715/files/chemeleon_mp.pt
```

Precompute the feature cache for all models (XGB, MLP) before training — a one-time step that runs on a login node (no GPU needed) and stores the cache in `outputs/feature_cache_routes`.

```bash
# 0. one-time feature cache (login node is fine — no GPU needed)
.venv/bin/python scripts/models/train.py --model xgb \
    --input data/sets/routes_train_val.csv \
    --config config/models_config_routes.yaml \
    --cache-dir outputs/feature_cache_routes --precompute
```

Launch the 5×5 nested CV as SLURM job arrays, one task per (seed, fold), then aggregate each backend's 25 folds. Folds write metrics, best parameters, trial tables, and models into `outputs/cv/`; aggregation writes the final refit plus `*_cv_metrics.csv` and `*_hparams.yaml` into `outputs/models/`.

```bash
# 1. all 25 (seed, fold) pairs per model — array idx/5 -> seed, idx%5 -> fold
sbatch slurm/train_cv_array_xgb.sh          # 5 seeds x 5 folds, 30 trials each
sbatch slurm/train_cv_array_mlp.sh          # 25 trials
sbatch slurm/train_cv_array_gnn.sh          # 15 trials

# 2. after all 25 folds of a model land
MODEL=xgb sbatch slurm/aggregate.sh
MODEL=mlp sbatch slurm/aggregate.sh
MODEL=gnn sbatch slurm/aggregate.sh
```

Or train directly inside a container rather than through SLURM, stamping the run with a timestamped `--prefix`. Writes the same per-fold artifacts under `outputs/cv/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
  python scripts/models/train.py \
  data/sets/routes_train_val.csv \
  --config configs/models_config_.yaml \
  --scaffold-col wh_smiles \
  --prefix `date +%Y%m%d_%H%M%S` \
  --device cuda \
  --molecule-col smiles \
  --target synthesizability \
```

Each fold's val predictions are scored with:

- regression: r2, rmse, mae, medae, max_error, explained_variance, bias, pearson_r, spearman_rho, kendall_tau
- binary @ 0.7: roc_auc, pr_auc, mcc, f1, precision, recall, specificity, balanced_accuracy, accuracy, cohen_kappa, pos_rate (the PR-AUC no-skill baseline), pred_pos_rate, tp/fp/tn/fn

### Evaluation

Rank the three backends against each other on their paired CV folds, using AutoRank. Writes the ranking table, paired fold scores, and metric summaries into `outputs/results/results_20260828_182305/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/models/evaluation.py \
    --models xgb_20260828_182305 mlp_20260828_182305 gnn_20260828_182305 \
    --config config/models_config_routes.yaml \
    --output-root outputs \
    --out results_20260828_182305
```

The same comparison, extended to score each backend's final refit on the held-out set. Adds `test_metrics.csv` and `test_predictions.pkl` to that results directory.

```bash
sbatch slurm/evaluate.sh

# OR:

srun -A berzelius-2026-299 -p berzelius --gpus=1 --time=00:30:00 --pty \
  apptainer exec --nv $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/models/evaluation.py \
    --models xgb_20260828_182305 mlp_20260828_182305 gnn_20260828_182305 \
    --config config/models_config_routes.yaml \
    --output-root outputs \
    --out results_20260828_182305 \
    --test-csv data/sets/routes_test.csv
```

#### Ensembles

Score the four ensemble strategies — best single, uniform, best backend, and Caruana selection — by predicting the test set with all 75 fold models. Writes `ensemble_strategies.csv`, a weight JSON per strategy, and the cached `cv_fold_test_predictions.pkl` that makes reruns cheap.

```bash
ENSEMBLE=1 sbatch slurm/evaluate.sh

# OR:

apptainer exec --nv $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
    python scripts/models/evaluation.py \
    --models xgb_20260828_182305 mlp_20260828_182305 gnn_20260828_182305 \
    --config config/models_config_routes.yaml \
    --output-root outputs \
    --out results_20260828_182305 \
    --test-csv data/sets/routes_test.csv \
    --ensemble

# Rerunning cheaply once fold predictions are cached (e.g. to retune Caruana
# without reloading 75 models):
ENSEMBLE=1 ENSEMBLE_ITERATIONS=200 sbatch slurm/evaluate.sh   # skips load/predict, reuses cv_fold_test_predictions.pkl
```

#### Compare Evidential vs. Ensembles

Rerun the ensemble scoring beside an evidential GNN's own uncertainty estimate, into `outputs/results/uncertainty/`. The released archives omit that checkpoint, so it has to be trained first.

```bash
apptainer exec --nv $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/models/evaluation.py \
    --models xgb_20260828_182305 mlp_20260828_182305 gnn_20260828_182305 \
    --config config/models_config_routes.yaml --output-root outputs \
    --test-csv data/sets/routes_test.csv --ensemble \
    --evidential-model gnn_routes_evidential --out uncertainty
```

### Push to HuggingFace

Package the Caruana-selected members into a Hugging Face model repo, first as a local staging directory, then pushed to the Hub. `RetroTAC.from_pretrained` accepts either one.

```bash
# Push to HF (local staging)
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
  python scripts/models/push_to_hf.py \
    --weights outputs/results/results_20260828_182305/ensemble_weights_caruana.json \
    --cv-dir outputs/cv --local-dir retrotac_staged

# Push to HF (remote)
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
  python scripts/models/push_to_hf.py \
    --weights outputs/results/results_20260828_182305/ensemble_weights_caruana.json \
    --cv-dir outputs/cv \
    --private \
    --repo-id ailab-bio/RetroTAC
```

### Compare to DeepPSA

Drop the molecules that appear in DeepPSA's own training data from our held-out set, so neither model is scored on data it has seen. Also drop the molecules spent on Caruana selection (`--caruana-selection`), which RetroTAC's ensemble saw while its weights were fitted. Writes the shared evaluation set to `data/deeppsa/shared_test_set/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/deeppsa/prepare_test_set.py \
    --caruana-selection outputs/results/results_20261109_162105/caruana_selection_smiles.csv
```

Run DeepPSA over that shared evaluation set, on CPU or GPU. Produces `data/deeppsa/deeppsa_preds.csv` with its `es`/`hs` softmax probabilities.

```bash
apptainer run --writable-tmpfs --app predict apptainer/deeppsa.sif \
    data/deeppsa/shared_test_set/shared_test_set.csv data/deeppsa/deeppsa_preds.csv

# OR, with GPU support:
srun -A berzelius-2026-299 -p berzelius --gpus=1 --time=00:30:00 --pty \
  apptainer run --nv --writable-tmpfs --app predict apptainer/deeppsa.sif \
    data/deeppsa/shared_test_set/shared_test_set.csv data/deeppsa/deeppsa_preds.csv
```

Score the same molecules with the pretrained RetroTAC ensemble. Produces `data/deeppsa/retrotac_preds.csv`, the input CSV with a `prediction` column appended.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
  python retrotac/cli.py \
    --input data/deeppsa/shared_test_set/shared_test_set.csv \
    --output data/deeppsa/retrotac_preds.csv \
    --smiles-col smiles \
    --batch-size 256 \
    --device cpu \
    --verbose

# Or with GPU support
srun -A berzelius-2026-299 -p berzelius --gpus=1 --time=00:30:00 --pty \
apptainer exec --nv $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
  python retrotac/cli.py \
    --input data/deeppsa/shared_test_set/shared_test_set.csv \
    --output data/deeppsa/retrotac_preds.csv \
    --smiles-col smiles \
    --batch-size 512 \
    --device cuda \
    --verbose
```

We compare against DeepPSA's `es` column (its softmax probability of being easy to
synthesize), not `hs`/`lable_pre`: `es`/`hs` are the two outputs of the same softmax
(`es + hs == 1`) and `lable_pre` is just DeepPSA's own threshold-at-0.5 call on `es`, so
`es` alone carries everything the other two would. `es` already uses our convention
(higher = easier), so unlike a categorical 0/1 label it needs no inversion. Pearson and
Spearman use `es`'s raw value; Kendall's tau instead thresholds `es` at 0.5 and our true
synthesizability/RetroTAC prediction at `--threshold` (T, default 0.7).

- Correlation between true synthesizability and DeepPSA `es`
- Correlation between RetroTAC's predictions and DeepPSA `es`

We expect a low correlation between true synthesizability and DeepPSA's `es`, and therefore a low correlation between RetroTAC's predictions and `es` as well.

Correlate the three. The Caruana-selection molecules are already absent from the shared test set (see above), so nothing is filtered here. Writes the correlation matrix, its plot, and a JSON summary into `outputs/deeppsa/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/deeppsa/compare_deeppsa_retrotac.py \
    --deeppsa-preds data/deeppsa/deeppsa_preds.csv \
    --retrotac-preds data/deeppsa/retrotac_preds.csv \
    --shared-test-set data/deeppsa/shared_test_set/shared_test_set.csv
```

## CheMeleon Domain Pretraining

An optional arm that adapts the GNN backbone to PROTAC chemical space *before* the fine-tuning in [Training](#training) above, using no labels. CheMeleon was pretrained by regressing a D-MPNN onto classical molecular descriptors of 1M PubChem molecules, with a random fraction of the descriptor targets masked out of the loss each step ([arXiv:2506.15792](https://arxiv.org/abs/2506.15792)); continuing that objective on PROTACs needs only SMILES, since the targets are computed from each molecule itself.

Build the pool from the enumerated PROTAC library's own train/validation/test splits. Every SMILES is standardized with `retrotac.chem_utils.std_smiles` — the same helper the surrogate's features use — and molecules also present in `data/routes/routes.csv` are removed, so the backbone never sees a molecule it will later be evaluated on. Writes `data/pretraining/pretraining_pool.csv`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/pretraining/build_pretraining_pool.py \
    --output data/pretraining/pretraining_pool.csv
```

Compute the descriptor targets into `data/pretraining/cache/` — pure CPU, so a login node is fine. This is its own step because RDKit's descriptor block costs ~50 ms per PROTAC and so has to be parallelized, which cannot be done from inside the training script: spawn-mode workers re-import their parent, torch and all, and eleven of them racing through that import were observed to die and leave the parent blocked forever.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/pretraining/compute_descriptor_targets.py \
    --pool-csv data/pretraining/pretraining_pool.csv \
    --max-mols 50000 --seed 42
```

Continue pretraining on those targets, then export the adapted encoder in the released checkpoint's format so it drops straight into `gnn.chemeleon_weights`. `--weights` is downloaded from Zenodo if absent. `--pool-csv`, `--max-mols` and `--seed` must match the step above; the cache stores the molecule list it was computed from and the run aborts rather than train against another selection's targets.

```bash
apptainer exec --nv $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/pretraining/pretrain_chemeleon.py \
    --pool-csv data/pretraining/pretraining_pool.csv \
    --weights data/external/chemeleon_mp.pt \
    --output data/external/chemeleon_mp_protac.pt \
    --max-mols 50000 --seed 42 --max-epochs 20 --batch-size 256 --device gpu
```

Then point `gnn.chemeleon_weights` in `config/models_config_routes.yaml` at `data/external/chemeleon_mp_protac.pt` and rerun `sbatch slurm/train_cv_array_gnn.sh`, so the domain-adapted and released backbones are compared under the same 5×5 CV.

Two deliberate departures from the published recipe, both recorded alongside the checkpoint in `chemeleon_mp_protac.json`:

- **Targets are RDKit descriptors** (`retrotac.descriptor_names.DESCRIPTOR_NAMES`, 208 of which 190 survive the constant-column filter on a 20k sample), not Mordred's ~1.6k. Mordred is unmaintained on current numpy and far too slow for 70-heavy-atom PROTACs. The released checkpoint ships only the message-passing encoder, so the pretraining head is rebuilt from scratch either way and a different target width costs no transferable weights.
- **`--max-lr` defaults to 1e-4**, an order of magnitude below the from-scratch schedule, because the encoder starts already trained.

A reference run on 20k molecules (19k train / 1k val, 8 epochs, batch 64, ~8.5 min per epoch on CPU — Metal gives nothing here, 20.2 mol/s against 20.8) took val loss from 0.368 to 0.0965 and val RMSE from 0.607 to 0.311, monotonically and without train/val separating (0.0955 vs 0.0965 at the end). Relative to the released weights the encoder moved 1.6% in `W_i` up to 10.5% in `W_o.bias` — adaptation, not overwriting. Early stopping never fired, so that run is bounded by `--max-epochs`, not converged; treat it as a floor.

## Negative Data

Score the enumerated PROTAC library with the ensemble, recording each molecule's mean prediction and its members' standard deviation. Produces `outputs/negative_data/predictions.csv`.

```bash
apptainer exec --nv $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
  python scripts/negative_data/predict_synthetic_data.py
```

Split the scored library at the median uncertainty, then take the 400 lowest- and 400 highest-scoring molecules within each half. Writes the four bucket CSVs (`{confident,uncertain}_{low,high}_predictions.csv`) into `outputs/negative_data/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/negative_data/isolate_synthetic_data_preds.py
```

Score the routes ShallowTree found for each of the four buckets, giving the route-derived label to hold the predictions against. Writes a `*_scored.csv` per bucket, plus diagnostic plots into `outputs/negative_data/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
    python retro_scores/route_scores/route_tree_score.py \
        --input data/negative_data/routes_confident_high.csv \
        --output data/negative_data/routes_confident_high_scored.csv \
        --config config/route_scoring.yaml \
        --route-col route \
        --resolved-col resolved \
        --smiles-col molecule \
        --output-dir outputs/negative_data/ \
        --make-plots

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
    python retro_scores/route_scores/route_tree_score.py \
        --input data/negative_data/routes_confident_low.csv \
        --output data/negative_data/routes_confident_low_scored.csv \
        --config config/route_scoring.yaml \
        --route-col route \
        --resolved-col resolved \
        --smiles-col molecule \
        --output-dir outputs/negative_data/ \
        --make-plots

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
    python retro_scores/route_scores/route_tree_score.py \
        --input data/negative_data/routes_uncertain_high.csv \
        --output data/negative_data/routes_uncertain_high_scored.csv \
        --config config/route_scoring.yaml \
        --route-col route \
        --resolved-col resolved \
        --smiles-col molecule \
        --output-dir outputs/negative_data/ \
        --make-plots

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
    python retro_scores/route_scores/route_tree_score.py \
        --input data/negative_data/routes_uncertain_low.csv \
        --output data/negative_data/routes_uncertain_low_scored.csv \
        --config config/route_scoring.yaml \
        --route-col route \
        --resolved-col resolved \
        --smiles-col molecule \
        --output-dir outputs/negative_data/ \
        --make-plots
```

Render a MaxMin-diverse grid of confident-low molecules, once labelled by true score and once by predicted score. Writes both PNGs into `figures/`.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
    python scripts/dataset/plot_dataset.py \
      data/negative_data/routes_confident_low_scored.csv \
      --smiles-col smiles \
      --target-col synthesizability \
      --method maxmin \
      --n-mols 20 \
      --output figures/routes_confident_low_maxmin.png

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \
    python scripts/dataset/plot_dataset.py \
      outputs/negative_data/confident_low_predictions.csv \
      --smiles-col "PROTAC SMILES" \
      --target-col prediction \
      --method maxmin \
      --n-mols 20 \
      --output figures/routes_confident_low_preds_maxmin.png
```

## Virtual Screening

Subsample the enumerated PROTAC library to 100K molecules:

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/screening/subsample_smiles.py \
    --input outputs/negative_data/synthetic_standardized.csv \
    --smiles-col "PROTAC SMILES" \
    --output-dir outputs/screening \
    --n 10000 --no-progress --seed 20261110
```

Run the screening methods over the subsample, writing the top-100 molecules per method into `outputs/screening/`. Each method's output is a CSV with the SMILES and its predicted synthesizability score.

```bash
for method in retrotac deeppsa rascore fsscore; do
  echo "Screening with $method"
  bash scripts/screening/run_screening.sh $method \
      --input outputs/negative_data/synthetic_standardized.csv \
      --smiles-col "PROTAC SMILES" --top-n 100 --output-dir outputs/screening
done

# SLURM jobs
for method in retrotac deeppsa rascore fsscore; do
  echo "Screening with $method"
  INPUT=outputs/negative_data/synthetic_standardized.csv SMILES_COL="PROTAC SMILES" OUTPUT_DIR=outputs/screening TOP_N=100 CHUNK_SIZE=5000 \
      sbatch --time=0-01:00:00 -J $method slurm/screen_candidates.sh $method
done

# Random control: 100 distinct SMILES, uniform, from the same 10k pool
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
    python scripts/screening/subsample_smiles.py \
        --input outputs/screening/synthetic_standardized_sample10000.csv \
        --smiles-col "PROTAC SMILES" \
        --output outputs/screening/random_top100.csv \
        --n 100
```

Aggregate the four screening sets plus the random control into a single CSV for plotting. Writes `outputs/screening/aggregated_screening_predictions.csv` with a `method` column.

```bash
# Aggregate all five sets (the four screens + the control)
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
    python scripts/screening/aggregate_screening_predictions.py \
        --input-dir outputs/screening --top-n 100 --smiles-col "PROTAC SMILES"
```

## LLM-as-Judge Route Scoring

An optional comparison arm, **not** part of the published label — the training target comes from `retro_scores/route_scores/route_tree_score.py`. Outputs land in `data/llm_scoring/`.

Note the bind differs from every other command here: `bind_live_repo.sh` mounts tracked paths individually and so does **not** mount `.env`, which is where `GEMINI_API_KEY` / `OPENROUTER_API_KEY` live. Binding the repo at its own path keeps `load_dotenv` working and leaves the input/output paths meaning the same thing inside and outside the container.

```bash
env -u PYTHONPATH apptainer exec --bind "$PWD":"$PWD" --pwd "$PWD" \
    apptainer/scoring.sif \
    python scripts/llm_scoring/llm_scoring.py \
        data/sets/routes_test.csv \
        data/llm_scoring/routes_with_score.csv \
        --k 3 --threads 8 --cot \
        --model openrouter/google/gemini-2.5-flash-lite
```

Run it **as a script, not with `-m`**: the modules import their siblings flatly, so `python -m scripts.llm_scoring.llm_scoring` fails. `apptainer/scoring.sif` is the only image carrying `dspy`. See `scripts/llm_scoring/README.md` for the PROTAC/non-PROTAC classifier and the SLURM submitters.

**Confirm your partition has outbound internet before a long run.** The judge calls an external API and compute nodes here have no reliable outbound access; `scripts/slurm/submit_llm_scoring.py --dry-run` prints the sbatch script without submitting.

## ShallowTree Sensitivity Analysis

Isolate 100 representative molecules from the enumerated PROTAC library to run ShallowTree on $N = 3$ different random seeds and with $M = 2$ different budgets, i.e., 30 (default) and 10 minutes.

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
    python scripts/shallowtree_sensitivity/isolate_candidates.py \
        --input outputs/negative_data/predictions.csv \
        --output-dir outputs/shallowtree_sensitivity \
        --seed 42 --n-jobs 16
```

Run the analysis:

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
  python scripts/shallowtree_sensitivity/stratum_summary.py \
      --input outputs/shallowtree_sensitivity/sensitivity_labels.csv \
      --output-dir outputs/shallowtree_sensitivity

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \
  python scripts/shallowtree_sensitivity/stratum_summary.py \
      --input outputs/shallowtree_sensitivity/sensitivity_labels.csv \
      --search-results outputs/shallowtree_sensitivity/sensitivity.csv \
      --output-dir outputs/shallowtree_sensitivity
```

## Planning Success Confounders

```bash
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
    python scripts/score_analysis/planning_success_confounders.py
```

## Train on E3-Split Folds

By default, the scaffold column is set to `wh_smiles` (warhead scaffold). To train on E3-split folds instead, set `SCAFFOLD_COL="e3_smiles"` and rerun the training commands below.

```bash
# 5x5 CV training
SCAFFOLD_COL="e3_smiles" CACHE_DIR=`pwd -LP`/outputs/feature_cache_routes_e3/ PREFIX=`date +%Y%m%d_%H%M%S`"_e3" sbatch slurm/train_cv_array_xgb.sh
SCAFFOLD_COL="e3_smiles" CACHE_DIR=`pwd -LP`/outputs/feature_cache_routes_e3/ PREFIX=`date +%Y%m%d_%H%M%S`"_e3" sbatch slurm/train_cv_array_mlp.sh
SCAFFOLD_COL="e3_smiles" CACHE_DIR=`pwd -LP`/outputs/feature_cache_routes_e3/ PREFIX=`date +%Y%m%d_%H%M%S`"_e3" sbatch slurm/train_cv_array_gnn.sh

# Aggregate the 25 folds per backend into a single refit and metrics table
MODEL=xgb PREFIX=20261113_172156_e3 \
  CACHE_DIR="$(pwd -LP)/outputs/feature_cache_routes_e3/" \
  sbatch slurm/aggregate.sh
MODEL=mlp PREFIX=20261113_172156_e3 \
  CACHE_DIR="$(pwd -LP)/outputs/feature_cache_routes_e3/" \
  sbatch slurm/aggregate.sh

MODEL=gnn PREFIX=20261113_172156_e3 \
  CACHE_DIR="$(pwd -LP)/outputs/feature_cache_routes_e3/" \
  sbatch slurm/aggregate.sh
```

Evaluate and run ensemble scoring on the E3-split folds.

```bash
apptainer exec --nv $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
    python scripts/models/evaluation.py \
    --models xgb_20261113_172156_e3 mlp_20261113_172156_e3 gnn_20261113_172156_e3 \
    --config config/models_config_routes.yaml \
    --output-root outputs \
    --out results_20261113_172156_e3 \
    --test-csv data/sets/routes_test.csv \
    --ensemble
```

## Plotting

Regenerate every figure and table in the paper, main text first and then the appendix. Each command writes into `figures/` or `outputs/appendix/`; the inline comments name the figure each one produces.

```bash
# Butina clustering
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/plot_butina_clustering.py \
    data/sets/adaptive_cluster_metrics.csv \
    --output-dir figures/butina/

# Correlation matrix only for structural information
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/correlation_analysis.py \
    data/retro_scoring/routes_mol_synth_scored.csv \
    figures/ \
    --method spearman \
    --high-corr-threshold 0.7 \
    --target-col synthesizability \
    --columns synthesizability struct_n_steps struct_n_BB struct_max_depth struct_lls struct_coupling_fraction struct_avg_branching struct_fragment_balance \
    --prefix corr_tree_struct

# Correlation matrix only
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/correlation_analysis.py \
    data/retro_scoring/routes_mol_synth_scored.csv \
    figures/ \
    --method spearman \
    --high-corr-threshold 0.7 \
    --target-col synthesizability \
    --columns synthesizability sa_score sc_score ra_score syba_score gasa_pred fs_score \
    --prefix corr_mol_scores

# Figure 1: Visualize tree routes
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/sample_route_tree.py data/routes/routes.csv \
    --output-dir figures/routes/route_trees --seed 0

apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/sample_route_tree.py data/routes/routes.csv \
    --output-dir figures/routes/route_trees --seed 1234 --n-examples 20

for i in {50..60}; do
  apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
    python scripts/dataset/sample_route_tree.py data/routes/routes.csv \
      --output-dir figures/routes/route_trees --seed $i
done

# Figure X: Correlation matrix and development vs. held-out distributions
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/dataset/plot_fig2.py \
    data/retro_scoring/routes_mol_synth_scored.csv \
    data/sets/routes_train_val.csv data/sets/routes_test.csv \
    figures/correlation_vs_distributions/

# Figure Y: Models comparison: Tukey HSD and scatter plots
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/models/plotting_evaluation.py \
    --results outputs/results/results_20260828_182305 \
    --out-dir figures/performance/

# Figure Z: Plot predictions of negative data
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
    python scripts/negative_data/plot_negative_data.py \
      --output-dir figures/

# Plot CV fold distributions
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
    python scripts/models/plotting_folds.py --input data/sets/routes_train_val.csv

# ------------------------------------------------------------------------------
# Appendix
# ------------------------------------------------------------------------------
# Data distributions: Butina cutoff sweep table + recomputed CV fold statistics
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/plotting_appendix/data_distributions.py

# Score-component ablation: re-derives the shipped score, tests weight/term variants
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/plotting_appendix/score_components.py

# HPO details: search-space budget, convergence, selected hyperparameters per fold
# Bind-mount the live repo and run everything inside the training container
BIND="$(bash apptainer/bind_live_repo.sh)"
apptainer exec $BIND apptainer/training.sif bash -c \
  "cd /opt/repo && PYTHONPATH=scripts/plotting_appendix python scripts/plotting_appendix/hpo_details.py"

# Normality diagnostics: Q-Q plots, Shapiro-Wilk, Levene's test behind the AutoRank comparison
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/plotting_appendix/normality_diagnostics.py

# Remaining performance: every CV/held-out metric not in the main-text tables
apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \
  python scripts/plotting_appendix/remaining_performance.py
```

## Training Pipeline Visualization

### Cross-validation scheme

Training uses **5x5 warhead scaffold-grouped cross-validation**: 5 outer seeds
(`cross_validation.seeds` in `config/models_config.yaml`) x5 outer folds
(`cross_validation.n_folds`) = 25 independent `(seed, fold_idx)` fits. Grouping by warhead Bemis–Murcko scaffold guarantees no scaffold spans a train/val boundary, at either nesting level.

#### Pipeline

```mermaid
flowchart TD
    IN["Input CSV<br/>(SMILES + target column)"] --> PRE["--precompute<br/>standardize SMILES once,<br/>cache Morgan FP + RDKit descriptors<br/>outputs/feature_cache/*.npz"]
    PRE --> LOOP["25 x (seed, fold_idx) runs<br/>5 seeds x 5 folds, one SLURM<br/>array task each"]

    subgraph ONEFOLD["run_single_fold(seed, fold_idx)"]
        direction TB
        S1["get_fold_indices()<br/>scaffold-grouped outer split"] --> S2["tune_inner_fold()<br/>Optuna TPE search, MINIMISING<br/>alpha*RMSE + (1-alpha)*(1-rho)/2<br/>on inner-val"]
        S2 --> S3["Refit best params<br/>on full outer-train"]
        S3 --> S4["Score refit model on outer-val:<br/>regression metrics + binary<br/>metrics @ classification_threshold"]
        S4 --> S5["Persist score_seed(S)_fold(F).json,<br/>model_seed(S)_fold(F),<br/>trials_seed(S)_fold(F).csv,<br/>best_params_seed(S)_fold(F).json"]
    end

    LOOP --> ONEFOLD
    ONEFOLD -->|repeat for all 25 seed/fold pairs| AGG["--aggregate<br/>once all 25 score JSONs exist"]
    AGG --> MEAN["mean +/- std of EVERY metric<br/>over 25 outer-val folds"]
    AGG --> PICK["pick hyperparams with best<br/>best_objective_inner (never outer)"]
    PICK --> REFIT["Refit final model<br/>on the FULL dataset"]
    REFIT --> OUT["outputs/models/model_prefix/<br/>model_prefix_final<br/>+ model_prefix_hparams.yaml<br/>+ model_prefix_cv_metrics.csv"]
```

#### Fold schematic — outer rotation

For one outer seed, scaffolds are shuffled with a seeded RNG then greedily
balanced into 5 groups `G0..G4`; each `fold_idx` in turn holds out a different
group as outer-val. All 5 seeds repeat this with an independent shuffle, giving
25 total outer-val evaluations.

```mermaid
flowchart TB
    classDef val fill:#f28e8e,stroke:#333,color:#000;
    classDef train fill:#8ecae6,stroke:#333,color:#000;

    subgraph SEED["one outer seed: shuffle scaffolds, balance into G0..G4"]
        direction LR
        subgraph FI0["fold_idx = 0"]
            direction TB
            A0[G0]:::val
            A1[G1]:::train
            A2[G2]:::train
            A3[G3]:::train
            A4[G4]:::train
        end
        subgraph FI1["fold_idx = 1"]
            direction TB
            B0[G0]:::train
            B1[G1]:::val
            B2[G2]:::train
            B3[G3]:::train
            B4[G4]:::train
        end
        subgraph FI2["fold_idx = 2"]
            direction TB
            C0[G0]:::train
            C1[G1]:::train
            C2[G2]:::val
            C3[G3]:::train
            C4[G4]:::train
        end
        subgraph FI3["fold_idx = 3"]
            direction TB
            D0[G0]:::train
            D1[G1]:::train
            D2[G2]:::train
            D3[G3]:::val
            D4[G4]:::train
        end
        subgraph FI4["fold_idx = 4"]
            direction TB
            E0[G0]:::train
            E1[G1]:::train
            E2[G2]:::train
            E3[G3]:::train
            E4[G4]:::val
        end
    end
```

#### Fold schematic — inner split (per outer fold)

The outer-train from the rotation above (4 of the 5 groups) is shuffled *again*
with an independent seed and split ~80/20 by scaffold
into inner-train/inner-val, used only by Optuna. The held-out outer-val group is
never touched during tuning — it only re-enters at the final scoring step.

```mermaid
flowchart LR
    OT["Outer-train<br/>4 of 5 scaffold groups"] --> SH2["Shuffle scaffolds again<br/>seed + fold_idx + 1000"]
    SH2 --> SPLIT["Greedily balance ~80/20 by scaffold"]
    SPLIT --> ITR["Inner-train (~80%)"]
    SPLIT --> IVAL["Inner-val (~20%)"]
    ITR --> OPT["Optuna study<br/>TPE sampler + MedianPruner<br/>n_trials trials"]
    IVAL --> OPT
    OPT --> BEST["best_params<br/>+ best_objective_inner"]
    BEST --> REFIT2["Refit on full outer-train"]
    OV["Outer-val<br/>held-out scaffold group"] --> SCORE["Evaluate refit model"]
    REFIT2 --> SCORE
    SCORE --> R2OUT["all metrics -> score_seed(S)_fold(F).json"]
```