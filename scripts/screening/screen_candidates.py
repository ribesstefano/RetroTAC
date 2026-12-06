"""screen_candidates.py
=====================
Rank a (large) CSV of SMILES by synthesizability and keep the top N candidates,
using one of four scorers: RetroTAC's Caruana ensemble, DeepPSA, RAscore, or
FSscore.

One method per invocation, because each method needs a *different* Apptainer
image (see "Containers" below and `apptainer/README.md`): there is no single
environment in which all four import. `scripts/screening/run_screening.sh` is
a thin wrapper that picks the right image and flags for a given `--method`, so
the normal entry point is that wrapper, not this file.

Output (both named after the method, in `--output-dir`)
------------------------------------------------------
    <method>_top<N>.csv     every input column of the selected rows, plus the
                            method's own score columns, plus `screening_score`
                            and `screening_rank` (1 = best). Sorted best first.
    <method>_report.txt     provenance + how the ranking was obtained: input,
                            method, container, row/NaN/duplicate accounting,
                            score distribution over everything scored vs. over
                            the selected subset, and the cutoff score.
    <method>_all_scores.csv only with `--save-all-scores`: the same columns for
                            *every* scored molecule, not just the selected N,
                            including rows whose score came back NaN. Written
                            chunk by chunk as the screen runs, so it survives a
                            job that dies before selection, and is what you want
                            for score distributions or cross-method correlation
                            rather than top-N overlap. No `screening_rank` --
                            ranks are a property of the selection, not the pool.

`screening_score` is the single column that defines the ranking. It is always
oriented so that **higher = more synthesizable**, for every method, so ranking
is always "largest first" and scores from different methods are at least
directionally comparable (they are *not* on a common scale -- see the report's
own note). Per method:

| `--method`  | `screening_score`           | other columns written                      |
|-------------|-----------------------------|--------------------------------------------|
| `retrotac`  | Caruana-weighted mean       | `retrotac_mean`, `retrotac_std`            |
| `deeppsa`   | `es` (P(easy-to-synth))     | `deeppsa_es`, `deeppsa_hs`, `deeppsa_label_pre` |
| `rascore`   | `ra_score` in [0, 1]        | `ra_score`                                 |
| `fsscore`   | raw `fs_score` (unbounded)  | `fs_score`, `fs_score_scaled`              |

Why FSscore's raw value and not its scaled one: `retro_scores/mol_scores/
fs_score.py` min-max normalizes *within the scored batch*, so a per-chunk
`fs_score_scaled` is not comparable across chunks and would corrupt a global
ranking. Ranking therefore uses the raw score (strictly monotone in the global
min-max anyway, so the ordering is identical), and `fs_score_scaled` is
recomputed once at the end over the selected rows only -- it is a within-report
convenience, not the ranking key.

Scale: the input may be millions of rows (e.g. `outputs/negative_data/
synthetic_standardized.csv`, ~1.3M), so the CSV is streamed in `--chunk-size`
chunks and only the running top N is held in memory. Nothing writes an
intermediate full-size scored CSV.

Containers
----------
Machine-independent form -- run from the repo root, one image per method:

    # RetroTAC ensemble (inference profile; add --nv on a GPU node and pass
    # --device cuda for the 13 GNN members)
    apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \\
        python scripts/screening/screen_candidates.py --method retrotac \\
            --input outputs/negative_data/synthetic_standardized.csv

    # RAscore / FSscore: the Python-3.10 `venv-scoring` interpreter *inside*
    # scoring.sif, not that image's default python (see apptainer/scoring.def)
    apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/scoring.sif \\
        /opt/venv-scoring/bin/python scripts/screening/screen_candidates.py \\
            --method rascore --input <input.csv>

    # DeepPSA: its own image, which carries the tool at /opt/deeppsa
    apptainer exec --bind "$PWD":/opt/repo --pwd /opt/repo apptainer/deeppsa.sif \\
        python scripts/screening/screen_candidates.py --method deeppsa \\
            --input <input.csv>

On Berzelius add `-A berzelius-2026-62 -p berzelius --gpus=1` to an `srun`/
`sbatch` wrapping any of the GPU paths, and `--nv` to the `apptainer` call.
No `module load` is needed for any of this: every interpreter and dependency
lives inside the image.

Usage
-----
    python scripts/screening/screen_candidates.py \\
        --method retrotac --top-n 100 \\
        --input outputs/negative_data/synthetic_standardized.csv \\
        --smiles-col "PROTAC SMILES" --output-dir outputs/screening
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

METHODS = ("retrotac", "deeppsa", "rascore", "fsscore")

# The ranking column every backend must produce, and the only one the
# selection logic reads. Higher = more synthesizable, for all four methods.
SCREENING_COL = "screening_score"
RANK_COL = "screening_rank"

# Image each method needs, for the report's reproducibility block (kept in
# sync with run_screening.sh, which is what actually launches them).
_METHOD_CONTAINER = {
    "retrotac": "apptainer/inference.sif (python)",
    "deeppsa": "apptainer/deeppsa.sif (python; tool at $DEEPPSA_DIR, default /opt/deeppsa)",
    "rascore": "apptainer/scoring.sif (/opt/venv-scoring/bin/python)",
    "fsscore": "apptainer/scoring.sif (/opt/venv-scoring/bin/python)",
}


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class Backend:
    """Scores a list of SMILES, one chunk at a time.

    A backend loads its model once in `__init__` (so a multi-chunk run does
    not pay the load cost per chunk) and returns, from `score`, a DataFrame
    with one row per input SMILES *in input order*, carrying its own named
    score columns plus `SCREENING_COL`. Unparseable/failed molecules get NaN
    rather than raising, so one bad SMILES cannot abort a million-row screen.
    """

    #: Columns this backend writes, in order, excluding SCREENING_COL.
    columns: Sequence[str] = ()
    #: Human-readable description of what SCREENING_COL holds, for the report.
    score_description: str = ""

    def score(self, smiles: List[str]) -> pd.DataFrame:
        raise NotImplementedError


class RetroTACBackend(Backend):
    """RetroTAC's 27-member Caruana ensemble (`retrotac.models.ensemble`)."""

    columns = ("retrotac_mean", "retrotac_std")
    score_description = (
        "RetroTAC Caruana-weighted ensemble mean of the trained synthesizability "
        "target (higher = easier to synthesize); retrotac_std is the unweighted "
        "spread across member models, reported but NOT used for ranking"
    )

    def __init__(self, model: str, device: str, load_strategy: str,
                 max_resident: Optional[int], n_jobs: int, gnn_batch_size: int) -> None:
        from retrotac.models.ensemble import RetroTAC

        self._n_jobs = n_jobs
        self._gnn_batch_size = gnn_batch_size
        self.source = model
        self.model = RetroTAC.from_pretrained(
            model, device=device, load_strategy=load_strategy, max_resident=max_resident,
        )

    def score(self, smiles: List[str]) -> pd.DataFrame:
        details = self.model.predict(
            smiles, return_details=True, n_jobs=self._n_jobs,
            gnn_batch_size=self._gnn_batch_size,
        )
        mean = np.asarray(details["mean"], dtype=float).reshape(-1)
        std = np.asarray(details["std"], dtype=float).reshape(-1)
        return pd.DataFrame({
            "retrotac_mean": mean,
            "retrotac_std": std,
            SCREENING_COL: mean,
        })


class DeepPSABackend(Backend):
    """DeepPSA (Zhang-Ran-0119/DeepPSA), driven as a subprocess.

    DeepPSA has no importable scoring API: `PSA.py` is a script that resolves
    its checkpoint, its DGL graph cache and its `result.csv` output relative to
    the current working directory. This mirrors what `apptainer/deeppsa.def`'s
    `predict` app does -- symlink-copy the tool tree into a real-disk scratch
    dir under /tmp (`cp -rs`, so the ~560 MB of weights cost nothing, and the
    graph cache lands on real disk rather than a RAM-backed overlay), run
    `PSA.py` there, read back `result.csv` -- once per chunk.

    `PSA.py` requires a `labels` column even for pure inference (filled with
    dummy zeros here) and reorders its output, so results are joined back on
    the SMILES string rather than by row position, exactly as
    `scripts/deeppsa/compare_deeppsa_retrotac.py` does.
    """

    columns = ("deeppsa_es", "deeppsa_hs", "deeppsa_label_pre")
    score_description = (
        "DeepPSA's `es` softmax output = P(easy to synthesize) in [0, 1] "
        "(higher = easier); `hs` == 1 - `es` and `lable_pre` is DeepPSA's own "
        "argmax of the two, both carried through unused for ranking"
    )

    def __init__(self, deeppsa_dir: Path, python_bin: str) -> None:
        self.deeppsa_dir = deeppsa_dir
        self.python_bin = python_bin
        script = deeppsa_dir / "PSA.py"
        if not script.is_file():
            raise FileNotFoundError(
                f"{script} not found -- --method deeppsa must run inside "
                "apptainer/deeppsa.sif (which bakes the tool in at /opt/deeppsa), "
                "or be pointed at a DeepPSA checkout with --deeppsa-dir"
            )
        self.source = str(deeppsa_dir)

    def score(self, smiles: List[str]) -> pd.DataFrame:
        # Deduplicate within the chunk: the join below is on the SMILES string,
        # so a repeated SMILES would fan out into extra rows.
        unique = list(dict.fromkeys(smiles))
        scratch = Path(tempfile.mkdtemp(prefix="deeppsa-screen."))
        try:
            subprocess.run(["cp", "-rs", f"{self.deeppsa_dir}/.", f"{scratch}/"], check=True)
            in_path = scratch / "screen_input.csv"
            pd.DataFrame({"smiles": unique, "labels": 0}).to_csv(in_path, index=False)
            subprocess.run([self.python_bin, "PSA.py", str(in_path)], cwd=scratch, check=True)
            result = pd.read_csv(scratch / "result.csv")
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        missing = {"smiles", "es", "hs"} - set(result.columns)
        if missing:
            raise RuntimeError(f"DeepPSA result.csv is missing column(s) {sorted(missing)}")
        # `lable_pre` is DeepPSA's own spelling; tolerate its absence.
        label_col = "lable_pre" if "lable_pre" in result.columns else None
        result = result.drop_duplicates(subset="smiles", keep="first").set_index("smiles")

        out = pd.DataFrame({
            "deeppsa_es": [result["es"].get(s, np.nan) for s in smiles],
            "deeppsa_hs": [result["hs"].get(s, np.nan) for s in smiles],
            "deeppsa_label_pre": (
                [result[label_col].get(s, np.nan) for s in smiles] if label_col
                else [np.nan] * len(smiles)
            ),
        }).astype({"deeppsa_es": float, "deeppsa_hs": float})
        out[SCREENING_COL] = out["deeppsa_es"]
        return out


class RAScoreBackend(Backend):
    """RAscore (Thakkar et al., 2021), the XGB model.

    Loads `RAScorerXGB` once and reuses the per-molecule, exception-swallowing
    call `retro_scores/mol_scores/ra_score.py` uses, rather than calling that
    module's `compute()` per chunk -- which would rebuild the scorer every
    chunk. Same scorer, same `safe_score` wrapper, same column name.
    """

    columns = ("ra_score",)
    score_description = (
        "RAscore retrosynthetic-accessibility probability in [0, 1] "
        "(higher = easier to synthesize); used unscaled, as in retro_scores"
    )

    def __init__(self) -> None:
        _ensure_retro_scores_importable()
        from mol_scores import ra_score  # noqa: F401  (import check / column names)
        from mol_scores._utils import safe_score
        from RAscore import RAscore_XGB
        from rdkit import RDLogger

        # Same reason as retro_scores/mol_scores/scoring.py: RAscore uses
        # rdkit's deprecated legacy Morgan API and would otherwise log once
        # per molecule.
        RDLogger.DisableLog("rdApp.*")
        self.columns = tuple(ra_score.COLUMNS)
        self._safe_score = safe_score
        self._scorer = RAscore_XGB.RAScorerXGB()
        self.source = "RAscore XGB (reymond-group/RAscore)"

    def score(self, smiles: List[str]) -> pd.DataFrame:
        raw = np.array(
            [self._safe_score(self._scorer.predict, smi) for smi in smiles], dtype=float
        )
        return pd.DataFrame({"ra_score": raw, SCREENING_COL: raw})


class FSScoreBackend(Backend):
    """FSscore (Neeser et al., 2024), via `retro_scores/mol_scores/fs_score.py`.

    Calls that module's `compute()` per chunk (it owns the host-backed graph
    cache tempdir workaround documented there) and keeps only the raw score:
    its `fs_score_scaled` is min-max normalized *within the chunk*, so it is
    meaningless across chunks. The scaled column is recomputed once over the
    selected rows at the end of the run instead.
    """

    columns = ("fs_score",)
    score_description = (
        "FSscore raw RankNet output, unbounded (higher = easier to synthesize). "
        "Raw, not scaled: fs_score_scaled is batch-relative, so it is "
        "recomputed over the selected rows only and is not the ranking key"
    )

    def __init__(self, device: str, batch_size: int, num_workers: int) -> None:
        _ensure_retro_scores_importable()
        from mol_scores import fs_score

        self._fs_score = fs_score
        self._device = device
        self._batch_size = batch_size
        self._num_workers = num_workers
        self.source = "FSscore RankNet checkpoint (schwallergroup/fsscore)"

    def score(self, smiles: List[str]) -> pd.DataFrame:
        scores = self._fs_score.compute(
            smiles, device=self._device, batch_size=self._batch_size,
            num_workers=self._num_workers,
        )
        raw = np.asarray(scores["fs_score"], dtype=float)
        return pd.DataFrame({"fs_score": raw, SCREENING_COL: raw})


def _ensure_retro_scores_importable() -> None:
    """Put `retro_scores/` on `sys.path` if `mol_scores` isn't installed.

    `apptainer/scoring.def` does `pip install -e retro_scores` into
    `venv-scoring`, so `import mol_scores` normally just works; this is the
    fallback for a hand-built `scoring_env` where it doesn't.
    """
    try:
        import mol_scores  # noqa: F401
        return
    except ImportError:
        pass
    candidates = [_PROJECT_ROOT / "retro_scores", Path("/opt/repo/retro_scores")]
    for path in candidates:
        if (path / "mol_scores" / "__init__.py").is_file():
            sys.path.insert(0, str(path))
            return
    raise ImportError(
        "cannot import `mol_scores`: --method rascore/fsscore must run inside "
        "apptainer/scoring.sif's /opt/venv-scoring/bin/python (see this file's "
        "module docstring), which has the heavy scoring stack installed"
    )


def build_backend(args: argparse.Namespace) -> Backend:
    """Instantiate the backend for `args.method`, loading its model now.

    Loading here (rather than on the first chunk) means a misconfiguration --
    wrong container, missing checkpoint, no GPU -- fails before the input CSV
    is touched, instead of after a long read.
    """
    if args.method == "retrotac":
        return RetroTACBackend(
            model=args.model, device=args.device, load_strategy=args.load_strategy,
            max_resident=args.max_resident, n_jobs=args.n_jobs,
            gnn_batch_size=args.gnn_batch_size,
        )
    if args.method == "deeppsa":
        return DeepPSABackend(deeppsa_dir=args.deeppsa_dir, python_bin=args.deeppsa_python)
    if args.method == "rascore":
        return RAScoreBackend()
    if args.method == "fsscore":
        return FSScoreBackend(
            device=args.device, batch_size=args.batch_size, num_workers=args.num_workers,
        )
    raise ValueError(f"unknown method: {args.method}")


# --------------------------------------------------------------------------
# Screening
# --------------------------------------------------------------------------
class Stats:
    """Row/score accounting accumulated across chunks, for the report."""

    def __init__(self) -> None:
        self.rows_read = 0
        self.rows_blank_smiles = 0
        self.rows_duplicate = 0
        self.rows_scored = 0
        self.rows_nan_score = 0
        self.chunks = 0
        self.scores: List[np.ndarray] = []

    def all_scores(self) -> np.ndarray:
        if not self.scores:
            return np.array([], dtype=float)
        return np.concatenate(self.scores)


def _iter_chunks(path: Path, smiles_col: str, chunk_size: int,
                 max_rows: Optional[int]) -> Iterator[pd.DataFrame]:
    """Yield chunks of `path`, stopping once `max_rows` rows have been yielded."""
    remaining = max_rows
    reader = pd.read_csv(path, chunksize=chunk_size, dtype={smiles_col: str})
    for chunk in reader:
        if smiles_col not in chunk.columns:
            raise KeyError(
                f"--smiles-col {smiles_col!r} not in {path} "
                f"(columns: {list(chunk.columns)})"
            )
        if remaining is not None:
            if remaining <= 0:
                return
            chunk = chunk.head(remaining)
            remaining -= len(chunk)
        yield chunk


def screen(input_path: Path, backend: Backend, smiles_col: str, top_n: int,
           chunk_size: int, max_rows: Optional[int], dedup: bool,
           progress: bool, all_scores_path: Optional[Path] = None) -> tuple[pd.DataFrame, Stats]:
    """Stream `input_path`, score every chunk, and keep the running top `top_n`.

    Args:
        input_path: CSV with a `smiles_col` column; may be far larger than RAM.
        backend: Loaded scorer (see `Backend`).
        smiles_col: SMILES column name in `input_path`.
        top_n: How many best-scoring rows to keep.
        chunk_size: Rows read -- and molecules scored per backend call -- at a time.
        max_rows: Stop after this many input rows (smoke tests); None = all.
        dedup: Drop a row whose SMILES string already appeared earlier in the
            input. Keeps a set of every SMILES seen, so memory grows with the
            number of distinct molecules.
        progress: Print a per-chunk progress line to stderr.
        all_scores_path: When given, append every scored chunk here (header
            written with the first chunk, truncating any previous file), so the
            full score distribution is kept and not just the selected rows.
            Appended per chunk rather than accumulated in memory, so the pool
            can stay larger than RAM and partial results survive a crash.

    Returns:
        `(selected, stats)` -- `selected` is the top-`top_n` rows, best first,
        with all input columns plus the backend's score columns, `screening_score`
        and `screening_rank`; `stats` is the accounting for the report.
    """
    stats = Stats()
    seen: set = set()
    best: Optional[pd.DataFrame] = None
    wrote_all_header = False
    t0 = time.time()

    for chunk in _iter_chunks(input_path, smiles_col, chunk_size, max_rows):
        stats.chunks += 1
        stats.rows_read += len(chunk)

        blank = chunk[smiles_col].isna() | (chunk[smiles_col].astype(str).str.strip() == "")
        stats.rows_blank_smiles += int(blank.sum())
        chunk = chunk[~blank]

        if dedup and len(chunk):
            is_dup = chunk[smiles_col].isin(seen) | chunk[smiles_col].duplicated(keep="first")
            stats.rows_duplicate += int(is_dup.sum())
            chunk = chunk[~is_dup]
            seen.update(chunk[smiles_col].tolist())

        if not len(chunk):
            continue

        chunk = chunk.reset_index(drop=True)
        scores = backend.score(chunk[smiles_col].tolist())
        if len(scores) != len(chunk):
            raise RuntimeError(
                f"{type(backend).__name__} returned {len(scores)} rows for "
                f"{len(chunk)} molecules -- refusing to misalign scores"
            )
        scored = pd.concat([chunk, scores.reset_index(drop=True)], axis=1)

        stats.rows_scored += len(scored)
        stats.scores.append(scored[SCREENING_COL].to_numpy(dtype=float))

        if all_scores_path is not None:
            # NaN-scored rows are kept here deliberately: which molecules a
            # method could not score is part of the pool's description.
            scored.to_csv(
                all_scores_path, index=False,
                mode="w" if not wrote_all_header else "a",
                header=not wrote_all_header,
            )
            wrote_all_header = True

        usable = scored[scored[SCREENING_COL].notna()]
        stats.rows_nan_score += len(scored) - len(usable)

        best = usable if best is None else pd.concat([best, usable], ignore_index=True)
        if len(best) > top_n:
            best = best.nlargest(top_n, SCREENING_COL, keep="first")

        if progress:
            print(
                f"[chunk {stats.chunks}] read={stats.rows_read} scored={stats.rows_scored} "
                f"kept={0 if best is None else len(best)} "
                f"elapsed={time.time() - t0:.1f}s",
                file=sys.stderr, flush=True,
            )

    if best is None or best.empty:
        selected = pd.DataFrame(columns=list(backend.columns) + [SCREENING_COL])
    else:
        selected = best.sort_values(SCREENING_COL, ascending=False, kind="mergesort")
        selected = selected.reset_index(drop=True)
        selected.insert(0, RANK_COL, np.arange(1, len(selected) + 1))
    return selected, stats


def _finalize_columns(selected: pd.DataFrame, method: str) -> pd.DataFrame:
    """Add any method-specific column that only makes sense post-selection.

    FSscore only: re-add `fs_score_scaled`, min-max over the *selected* rows
    (see `FSScoreBackend`). Every other method is already complete.
    """
    if method == "fsscore" and len(selected):
        raw = selected["fs_score"].to_numpy(dtype=float)
        span = np.nanmax(raw) - np.nanmin(raw)
        selected["fs_score_scaled"] = (
            (raw - np.nanmin(raw)) / span if span > 0 else np.full_like(raw, 0.5)
        )
    return selected


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def _describe(values: np.ndarray) -> List[str]:
    """Format count/NaN/min/quantiles/max of `values` as report lines."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return ["  n = 0 (no finite scores)"]
    q = np.percentile(finite, [1, 25, 50, 75, 99])
    return [
        f"  n           : {finite.size}",
        f"  mean +- std : {finite.mean():.6f} +- {finite.std(ddof=0):.6f}",
        f"  min / max   : {finite.min():.6f} / {finite.max():.6f}",
        f"  p1 / p25    : {q[0]:.6f} / {q[1]:.6f}",
        f"  median      : {q[2]:.6f}",
        f"  p75 / p99   : {q[3]:.6f} / {q[4]:.6f}",
    ]


def write_report(path: Path, args: argparse.Namespace, backend: Backend,
                 selected: pd.DataFrame, stats: Stats, csv_path: Path,
                 elapsed: float, all_scores_path: Optional[Path] = None) -> None:
    """Write the human-readable `<method>_report.txt` next to the CSV."""
    all_scores = stats.all_scores()
    lines: List[str] = []
    add = lines.append

    add("=" * 78)
    add(f"Synthesizability screening report -- method: {args.method}")
    add("=" * 78)
    add("")
    add(f"generated (UTC)   : {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    add(f"wall time         : {elapsed:.1f} s")
    add(f"host / platform   : {socket.gethostname()} / {platform.machine()}")
    add(f"python            : {sys.version.split()[0]} ({sys.executable})")
    add(f"expected container: {_METHOD_CONTAINER[args.method]}")
    add(f"model / source    : {getattr(backend, 'source', 'n/a')}")
    # shlex.join, so an argument containing spaces (e.g. --smiles-col
    # "PROTAC SMILES") stays copy-pasteable out of the report.
    add(f"command           : {shlex.join(sys.argv)}")
    add("")
    add("Input")
    add("-----")
    add(f"  file        : {args.input}")
    add(f"  smiles col  : {args.smiles_col}")
    add(f"  chunk size  : {args.chunk_size}")
    add(f"  max rows    : {args.max_rows if args.max_rows is not None else 'all'}")
    add(f"  dedup SMILES: {args.dedup}")
    add("")
    add("Row accounting")
    add("--------------")
    add(f"  rows read                 : {stats.rows_read}")
    add(f"  dropped, blank SMILES     : {stats.rows_blank_smiles}")
    add(f"  dropped, duplicate SMILES : {stats.rows_duplicate}")
    add(f"  molecules scored          : {stats.rows_scored} (in {stats.chunks} chunk(s))")
    add(f"  scored but NaN (unusable) : {stats.rows_nan_score}")
    add(f"  rankable                  : {stats.rows_scored - stats.rows_nan_score}")
    add(f"  selected (top N)          : {len(selected)} of {args.top_n} requested")
    add("")
    add("Ranking")
    add("-------")
    add(f"  ranking column : {SCREENING_COL} (sorted descending; rank 1 = best)")
    add(f"  definition     : {backend.score_description}")
    add("  orientation    : higher = more synthesizable (true for all four methods,")
    add("                   so ranks are directionally comparable across methods;")
    add("                   the raw values are NOT on a common scale and must not")
    add("                   be compared numerically between methods.")
    if len(selected):
        cutoff = float(selected[SCREENING_COL].iloc[-1])
        add(f"  best score     : {float(selected[SCREENING_COL].iloc[0]):.6f}")
        add(f"  cutoff score   : {cutoff:.6f} (lowest score that made the cut)")
        if all_scores.size:
            finite = all_scores[np.isfinite(all_scores)]
            if finite.size:
                pct = 100.0 * float((finite >= cutoff).sum()) / finite.size
                add(f"  selectivity    : top {pct:.4f}% of all rankable molecules")
    add("")
    add(f"{SCREENING_COL} over everything scored")
    add("-" * 40)
    lines.extend(_describe(all_scores))
    add("")
    add(f"{SCREENING_COL} over the selected top {len(selected)}")
    add("-" * 40)
    lines.extend(_describe(
        selected[SCREENING_COL].to_numpy(dtype=float) if len(selected) else np.array([])
    ))
    add("")
    add("Outputs")
    add("-------")
    add(f"  candidates CSV : {csv_path}")
    if all_scores_path is not None:
        add(f"  all scores CSV : {all_scores_path} (every scored molecule; no "
            f"screening_rank{', and no fs_score_scaled -- it is selection-relative' if args.method == 'fsscore' else ''})")
    add(f"  this report    : {path}")
    add(f"  CSV columns    : {', '.join(selected.columns)}" if len(selected) else
        "  CSV columns    : (empty selection)")
    add("")

    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for one screening run."""
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--method", required=True, choices=METHODS,
                    help="scorer to screen with (one per run; each needs its own container)")
    ap.add_argument("--input", required=True, type=Path, help="CSV with a SMILES column")
    ap.add_argument("--smiles-col", default="SMILES", help="SMILES column name in --input")
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/screening"),
                    help="directory for <method>_top<N>.csv and <method>_report.txt")
    ap.add_argument("--top-n", type=int, default=100, help="how many best candidates to keep")
    ap.add_argument("--chunk-size", type=int, default=5000,
                    help="rows read, and molecules scored per backend call, at a time")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="stop after this many input rows (smoke tests); default: all")
    ap.add_argument("--save-all-scores", action="store_true",
                    help="also write <method>_all_scores.csv: every scored molecule "
                         "(NaN scores included), not just the selected top N")
    ap.add_argument("--no-dedup", dest="dedup", action="store_false",
                    help="keep duplicate SMILES instead of scoring each molecule once")
    ap.add_argument("--no-progress", dest="progress", action="store_false",
                    help="suppress the per-chunk progress line on stderr")
    ap.set_defaults(dedup=True, progress=True)

    g = ap.add_argument_group("retrotac")
    g.add_argument("--model", default="ailab-bio/RetroTAC",
                   help="ensemble: Hub repo id or a local directory (offline nodes)")
    g.add_argument("--load-strategy", choices=["eager", "lazy", "stream"], default="eager",
                   help="how many ensemble members stay resident in memory")
    g.add_argument("--max-resident", type=int, default=None,
                   help="with --load-strategy lazy: cap on resident members")
    g.add_argument("--n-jobs", type=int, default=1, help="featurization parallelism")
    g.add_argument("--gnn-batch-size", type=int, default=64,
                   help="molecules per GPU forward pass for the GNN members")

    g = ap.add_argument_group("retrotac / fsscore")
    g.add_argument("--device", default="cpu",
                   help="compute device; 'cpu', 'cuda', or (fsscore only) 'auto'. "
                        "Note 'auto'/'cuda' fail on the Berzelius login node, whose "
                        "GPU is compute_mode=Prohibited -- use a SLURM allocation")

    g = ap.add_argument_group("fsscore")
    g.add_argument("--batch-size", type=int, default=128, help="FSscore RankNet batch size")
    g.add_argument("--num-workers", type=int, default=4, help="FSscore dataloader workers")

    g = ap.add_argument_group("deeppsa")
    g.add_argument("--deeppsa-dir", type=Path,
                   default=Path(os.environ.get("DEEPPSA_DIR", "/opt/deeppsa")),
                   help="DeepPSA checkout holding PSA.py (baked into deeppsa.sif)")
    g.add_argument("--deeppsa-python", default="python",
                   help="interpreter used to run PSA.py inside the DeepPSA environment")

    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Load the backend, screen the input, write the CSV + report."""
    args = parse_args(argv)
    if args.top_n < 1:
        raise SystemExit("--top-n must be >= 1")
    if not args.input.is_file():
        raise SystemExit(f"--input not found: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{args.method}_top{args.top_n}.csv"
    report_path = args.output_dir / f"{args.method}_report.txt"
    all_scores_path = (
        args.output_dir / f"{args.method}_all_scores.csv" if args.save_all_scores else None
    )

    t0 = time.time()
    backend = build_backend(args)
    selected, stats = screen(
        args.input, backend, args.smiles_col, args.top_n, args.chunk_size,
        args.max_rows, args.dedup, args.progress, all_scores_path=all_scores_path,
    )
    selected = _finalize_columns(selected, args.method)
    selected.to_csv(csv_path, index=False)
    elapsed = time.time() - t0
    write_report(report_path, args, backend, selected, stats, csv_path, elapsed,
                 all_scores_path=all_scores_path)

    print(
        f"{args.method}: scored {stats.rows_scored} molecules, kept {len(selected)} "
        f"-> {csv_path} (report: {report_path})"
        + (f" (all scores: {all_scores_path})" if all_scores_path else "")
    )


if __name__ == "__main__":
    main()
