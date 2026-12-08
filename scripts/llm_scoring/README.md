# Scoring routes with LLMs

## Running these scripts

Run them **as scripts**, from the repo root, inside `apptainer/scoring.sif` — the only image
whose profile carries `dspy`:

```bash
env -u PYTHONPATH apptainer exec --bind "$PWD":"$PWD" --pwd "$PWD" \
    apptainer/scoring.sif python scripts/llm_scoring/llm_scoring.py \
    data/sets/routes_test.csv out.csv --k 3 --threads 8
```

`python -m scripts.llm_scoring.llm_scoring` does **not** work: these modules import their
siblings flatly (`from models import ...`, `from route_parsing import ...`), which resolves only
when the script's own directory is on `sys.path` — which is what running a file, rather than
`-m`, does. The empty `__init__.py` is a historical artifact and does not make package-style
import work.

API keys come from `.env` at the repo root (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`), read by
`load_dotenv`. Never pass a key on the command line.

Route CSVs are read through `route_parsing._COLUMN_ALIASES`, so both today's
`smiles`/`buildingBlocks`/`resolvedDepth` and the older `SMILES`/`BBs`/`resolved_depth`
spellings work. This matters: a column the parser cannot find does not raise — it silently
drops every building block and re-tags purchasable leaves as UNRESOLVED dead ends.

For SLURM, use `scripts/slurm/submit_llm_scoring.py --dry-run` first and read the generated
script.

## Scoring routes

A full run, with the container prefix spelled out once as `$RUN`:

```bash
RUN='env -u PYTHONPATH apptainer exec --bind '"$PWD"':'"$PWD"' --pwd '"$PWD"' apptainer/scoring.sif python'

$RUN scripts/llm_scoring/llm_scoring.py \
    data/routes/routes.csv \
    data/llm_scoring/routes_with_score_`date +%Y%m%d%H%M%S`.csv \
    --k 3 \
    --cot \
    --threads 8 \
    --limit 200 \
    --model openrouter/google/gemini-2.5-flash-lite
```

Signatures, output schemas, and the DSPy scoring modules live in `models.py`.

## Classifying PROTAC / non-PROTAC

`classify_protac.py` runs a separate, opt-in DSPy judge (`models.ProtacClassifier`)
on a plain SMILES CSV -- no route/AiZynthFinder columns required:

```bash
$RUN scripts/llm_scoring/classify_protac.py \
    data/some_molecules.csv \
    data/llm_scoring/molecules_classified_`date +%Y%m%d%H%M%S`.csv \
    --smiles-column SMILES \
    --rationale \
    --threads 8 \
    --model openrouter/google/gemini-2.5-flash-lite
```

## Submitting to SLURM

The submitters are pure stdlib, but this cluster's host `python3` predates
`from __future__ import annotations`, so run them through an image too. They generate the
sbatch script that wraps the job in `apptainer/scoring.sif`; pass `--dry-run` to print it
without submitting.

```bash
SUBMIT='env -u PYTHONPATH apptainer exec --bind '"$PWD"':'"$PWD"' --pwd '"$PWD"' ../TACKOS/containers/tackos_transformer.sif python'

$SUBMIT scripts/slurm/submit_classify_protac.py \
    --in-csv data/routes/routes.csv \
    --out-csv data/llm_scoring/routes_with_classification_`date +%Y%m%d%H%M%S`.csv \
    --account berzelius-2026-62 \
    --cpus 16 \
    --threads 16 \
    --limit 100 \
    --model openrouter/google/gemini-2.5-flash-lite

$SUBMIT scripts/slurm/submit_llm_scoring.py \
    --in-csv data/routes/routes.csv \
    --out-csv data/llm_scoring/routes_with_score_`date +%Y%m%d%H%M%S`.csv \
    --account berzelius-2026-62 \
    --cpus 16 \
    --threads 16 \
    --k 3 \
    --model openrouter/google/gemini-2.5-flash-lite
```

**Check that your partition has outbound internet before a long run.** The judge calls
Gemini/OpenRouter, and compute nodes here have no reliable outbound access; a call that
cannot reach the API fails per row.