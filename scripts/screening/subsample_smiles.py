"""subsample_smiles.py
====================
Draw a uniform random sample of `--n` distinct SMILES from a (large) CSV,
writing the selected rows -- every input column preserved -- to a new CSV.

Why this exists: screening the full 1.3M-molecule negative-data set with
`screen_candidates.py` is a multi-day job per method, and
`screen_candidates.py` only serializes its top-N at the very end, so a job
that hits its Slurm wall time produces nothing at all. Screening a uniform
subsample instead turns that into a bounded, predictable run, at the cost of
covering only part of the library.

"Uniform, without repetition" means both halves of that phrase:

  * **Without repetition** -- the output holds no duplicate SMILES string, and
    no input row is selected twice. Duplicates in the input are collapsed to
    their first occurrence *before* sampling, so a molecule that appears 50
    times is one candidate, not 50. Sampling the raw rows instead would
    over-represent exactly the molecules the generator emitted most often.
  * **Uniform** -- every distinct molecule has the same probability of being
    selected. Implemented by sampling positions out of the deduplicated
    population with `numpy.random.Generator.choice(..., replace=False)`, not
    by taking a prefix, a stride, or a per-chunk quota (all three are biased
    whenever the input is ordered, and this input is concatenated
    `source_file` by `source_file`, so it very much is).

Two streaming passes, so peak memory does not scale with the file size:

    pass 1  read the SMILES column only; record the global row index of each
            molecule's FIRST occurrence.
    --      draw `n` of those indices uniformly without replacement.
    pass 2  re-read in chunks, keep the rows whose global index was drawn.

Memory is dominated by pass 1's set of distinct SMILES strings (~1.3M strings
for the full negative-data set, a few hundred MB) plus an int64 index array.

Output (in `--output-dir`)
--------------------------
    <stem>_sample<N>.csv        the selected rows, all input columns, in
                                original input order (the sample is random;
                                its ORDER carries no information, and keeping
                                input order makes the file diffable).
    <stem>_sample<N>.report.txt provenance: input, seed, row/duplicate/blank
                                accounting, and the exact command.

The `--seed` default is fixed, so re-running reproduces the same sample; the
report records it either way.

Usage
-----
    python scripts/screening/subsample_smiles.py \
        --input outputs/negative_data/synthetic_standardized.csv \
        --smiles-col "PROTAC SMILES" \
        --output-dir outputs/screening \
        --n 100000

Needs only pandas + numpy, so the repo's own .venv runs it -- no container.
"""

from __future__ import annotations

import argparse
import platform
import shlex
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd


def _iter_chunks(path: Path, chunk_size: int,
                 usecols: Optional[List[str]] = None,
                 dtype: Optional[dict] = None) -> Iterator[pd.DataFrame]:
    """Yield `path` in chunks of `chunk_size` rows."""
    reader = pd.read_csv(path, chunksize=chunk_size, usecols=usecols, dtype=dtype)
    for chunk in reader:
        yield chunk


def first_occurrence_indices(path: Path, smiles_col: str, chunk_size: int,
                             progress: bool) -> tuple[np.ndarray, int, int, int]:
    """Find the global row index of every distinct SMILES' first occurrence.

    Reads only `smiles_col`, which is what keeps this pass cheap on a wide CSV.

    Args:
        path: Input CSV.
        smiles_col: SMILES column name.
        chunk_size: Rows read at a time.
        progress: Print a per-chunk line to stderr.

    Returns:
        `(first_idx, rows_read, n_blank, n_duplicate)` -- `first_idx` is a
        sorted int64 array of 0-based row indices (row 0 = the first data row,
        the header excluded), one per distinct molecule.
    """
    seen: set[str] = set()
    kept: List[np.ndarray] = []
    rows_read = 0
    n_blank = 0
    n_duplicate = 0

    for chunk in _iter_chunks(path, chunk_size, usecols=[smiles_col],
                              dtype={smiles_col: str}):
        if smiles_col not in chunk.columns:
            raise KeyError(
                f"--smiles-col {smiles_col!r} not in {path} "
                f"(columns: {list(chunk.columns)})"
            )
        offset = rows_read
        rows_read += len(chunk)

        # Work in POSITIONS within the chunk, never pandas' own index: a
        # chunked read carries a file-global index, which makes
        # `offset + index` double-count. Positions make the mapping explicit
        # and independent of how pandas chose to number the chunk.
        values = chunk[smiles_col].to_numpy(dtype=object, copy=False)

        # Treat NaN and whitespace-only as absent -- same convention as
        # screen_candidates.py, so the two agree on what counts as a molecule.
        blank = np.fromiter(
            (v is None or (isinstance(v, float) and np.isnan(v))
             or str(v).strip() == "" for v in values),
            dtype=bool, count=len(values))
        n_blank += int(blank.sum())

        keep = np.zeros(len(values), dtype=bool)
        # One pass over the non-blank entries handles within-chunk and
        # across-chunk duplicates together: `seen` is updated as we go, so the
        # second copy of a molecule inside this same chunk is already in it.
        for pos in np.flatnonzero(~blank):
            smi = values[pos]
            if smi in seen:
                n_duplicate += 1
                continue
            seen.add(smi)
            keep[pos] = True

        if keep.any():
            kept.append(offset + np.flatnonzero(keep).astype(np.int64))

        if progress:
            print(f"  scanned {rows_read:,} rows, {len(seen):,} distinct",
                  file=sys.stderr, flush=True)

    first_idx = (np.concatenate(kept) if kept else np.empty(0, dtype=np.int64))
    return first_idx, rows_read, n_blank, n_duplicate


def collect_rows(path: Path, wanted: np.ndarray, chunk_size: int,
                 progress: bool) -> pd.DataFrame:
    """Re-read `path` and return the rows whose global index is in `wanted`.

    Args:
        path: Input CSV.
        wanted: Sorted array of 0-based global row indices to keep.
        chunk_size: Rows read at a time.
        progress: Print a per-chunk line to stderr.

    Returns:
        The selected rows, all columns, in input order.
    """
    out: List[pd.DataFrame] = []
    rows_read = 0
    found = 0

    for chunk in _iter_chunks(path, chunk_size):
        offset = rows_read
        rows_read += len(chunk)
        # Build the chunk's own global position range and intersect with
        # `wanted`. iloc (not loc) because these are positions, not labels --
        # a chunked read's index is file-global and would misalign.
        global_pos = np.arange(offset, offset + len(chunk), dtype=np.int64)
        mask = np.isin(global_pos, wanted)
        if mask.any():
            picked = chunk.iloc[np.flatnonzero(mask)]
            out.append(picked)
            found += len(picked)
        if progress:
            print(f"  collected {found:,}/{len(wanted):,}", file=sys.stderr, flush=True)
        if found == len(wanted):
            break

    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def write_report(path: Path, args: argparse.Namespace, rows_read: int,
                 n_distinct: int, n_blank: int, n_duplicate: int,
                 n_selected: int, elapsed: float) -> None:
    """Write the provenance/accounting report next to the sampled CSV."""
    lines: List[str] = []
    add = lines.append

    add("SMILES subsample")
    add("================")
    add(f"generated         : {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    add(f"host              : {socket.gethostname()} ({platform.machine()})")
    add(f"python            : {sys.version.split()[0]} ({sys.executable})")
    add(f"command           : {shlex.join(sys.argv)}")
    add(f"elapsed           : {elapsed:.1f} s")
    add("")
    add("Input")
    add("-----")
    add(f"file              : {args.input}")
    add(f"smiles column     : {args.smiles_col}")
    add(f"rows read         : {rows_read:,}")
    add(f"blank SMILES      : {n_blank:,}")
    add(f"duplicate SMILES  : {n_duplicate:,} (collapsed to first occurrence)")
    add(f"distinct molecules: {n_distinct:,}")
    add("")
    add("Sampling")
    add("--------")
    add(f"requested n       : {args.n:,}")
    add(f"selected          : {n_selected:,}")
    add(f"seed              : {args.seed}")
    add("scheme            : uniform without replacement over the DISTINCT")
    add("                    molecules (numpy Generator.choice, replace=False).")
    add("                    Duplicates are collapsed before sampling, so a")
    add("                    molecule's input frequency does not affect its")
    add("                    chance of selection.")
    if n_distinct:
        add(f"coverage          : {100.0 * n_selected / n_distinct:.3f}% of distinct molecules")
    add("row order         : original input order (the sample is random; the")
    add("                    order of the output file carries no information)")
    add("")
    add("Note")
    add("----")
    add("A screen over this file characterizes the sampled subset, not the full")
    add("library: the best molecule in the library is very probably not in it.")
    add("Treat the resulting top-N as 'best of this sample'.")

    path.write_text("\n".join(lines) + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Uniformly sample N distinct SMILES from a CSV, preserving all columns.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input", required=True, type=Path, help="CSV with a SMILES column")
    ap.add_argument("--smiles-col", default="SMILES", help="SMILES column name in --input")
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/screening"),
                    help="directory for the sampled CSV and its report")
    ap.add_argument("--output", type=Path, default=None,
                    help="explicit output CSV path (overrides --output-dir naming)")
    ap.add_argument("-n", "--n", type=int, default=100_000,
                    help="how many distinct SMILES to select")
    ap.add_argument("--seed", type=int, default=20261110,
                    help="RNG seed, so the sample is reproducible")
    ap.add_argument("--chunk-size", type=int, default=200_000,
                    help="rows read per chunk")
    ap.add_argument("--allow-fewer", action="store_true",
                    help="if the input holds fewer than n distinct molecules, "
                         "write them all instead of failing")
    ap.add_argument("--no-progress", dest="progress", action="store_false",
                    help="suppress per-chunk progress lines on stderr")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t0 = time.time()

    if args.n <= 0:
        raise SystemExit("--n must be positive")
    if not args.input.is_file():
        raise SystemExit(f"input not found: {args.input}")

    if args.output is not None:
        csv_path = args.output
        out_dir = csv_path.parent
    else:
        out_dir = args.output_dir
        csv_path = out_dir / f"{args.input.stem}_sample{args.n}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = csv_path.with_suffix(".report.txt")

    print(f"pass 1/2: scanning {args.input} for distinct {args.smiles_col!r}",
          file=sys.stderr, flush=True)
    first_idx, rows_read, n_blank, n_duplicate = first_occurrence_indices(
        args.input, args.smiles_col, args.chunk_size, args.progress)
    n_distinct = len(first_idx)
    print(f"  {rows_read:,} rows, {n_distinct:,} distinct molecules",
          file=sys.stderr, flush=True)

    if n_distinct == 0:
        raise SystemExit(f"no usable SMILES found in {args.input}")

    n = args.n
    if n > n_distinct:
        if not args.allow_fewer:
            raise SystemExit(
                f"asked for {n:,} distinct SMILES but {args.input} has only "
                f"{n_distinct:,}. Re-run with --allow-fewer to take them all."
            )
        print(f"  only {n_distinct:,} distinct available; taking all of them",
              file=sys.stderr, flush=True)
        n = n_distinct

    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(first_idx, size=n, replace=False)
    chosen.sort()

    print(f"pass 2/2: collecting {n:,} selected rows", file=sys.stderr, flush=True)
    selected = collect_rows(args.input, chosen, args.chunk_size, args.progress)

    if len(selected) != n:
        raise SystemExit(
            f"internal error: selected {len(selected)} rows but expected {n}"
        )
    # Belt and braces: the whole point of this script is "no repetition".
    n_unique = selected[args.smiles_col].nunique()
    if n_unique != len(selected):
        raise SystemExit(
            f"internal error: {len(selected)} rows but only {n_unique} distinct SMILES"
        )

    selected.to_csv(csv_path, index=False)
    elapsed = time.time() - t0
    write_report(report_path, args, rows_read, n_distinct, n_blank,
                 n_duplicate, len(selected), elapsed)

    print(f"wrote {len(selected):,} rows ({n_unique:,} distinct SMILES) "
          f"-> {csv_path} (report: {report_path})")


if __name__ == "__main__":
    main()
