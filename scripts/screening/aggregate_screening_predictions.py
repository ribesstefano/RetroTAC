"""aggregate_screening_predictions.py
==================================
Combine the per-method outputs of `screen_candidates.py` into one view: the
deduplicated SMILES to hand to ShallowTree, a long-format table of every
method's top-N picks, and a report on how much the methods agree.

Reads, from `--input-dir` (default `outputs/screening`), for each method:
    <method>_top<N>.csv        required -- that method's selected candidates
    <method>_all_scores.csv    optional -- every scored molecule (written by
                               `screen_candidates.py --save-all-scores`).
                               Present => pool-wide statistics and
                               cross-method rank correlations; absent => the
                               report falls back to top-N-only statistics.
A method whose top-N CSV is missing is skipped with a warning, so this can be
run while some screens are still going.

The method named `random` is a special case: an **unscored control**, written by
`subsample_smiles.py` as a uniform random sample of distinct molecules rather
than by `screen_candidates.py`. It has no `screening_score` and no ranking, so
it is excluded from every score-based statistic but included in the union, the
deduplication and the overlap matrix -- it is the baseline that says how much
of the methods' agreement is better than chance, and it gives ShallowTree a
control group scored blind alongside the real picks.

Writes, into `--output-dir` (default the same directory):
    unique_smiles.csv          one row per distinct SMILES in the union of the
                               top-N sets, with the methods that picked it --
                               the input for a ShallowTree run (see
                               `--smiles-out-col`; only that column is needed,
                               the rest is provenance).
    top_candidates.csv         long format, one row per (SMILES, method): the
                               score and rank that method gave it. Rows a
                               method did not select are absent, not NaN.
    aggregation_report.txt     per-method distributions, the top-N overlap
                               matrix, pairwise rank correlations over the
                               shared pool, consensus picks, and how each
                               method ranks the others' picks.

Why long format for `top_candidates.csv` rather than one column per method:
the four scores are on different, non-comparable scales (see
`screen_candidates.py`), so a wide table invites reading across a row as if
the numbers were commensurable. Long format keeps score and method together.
Use `--wide` if you want the pivot anyway.

Needs pandas/numpy, plus scipy for the rank correlations (skipped with a note
if scipy is absent). `apptainer/inference.sif` has all three:

    apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/inference.sif \\
        python scripts/screening/aggregate_screening_predictions.py

Usage
-----
    python scripts/screening/aggregate_screening_predictions.py \\
        --input-dir outputs/screening --top-n 100 \\
        --smiles-col "PROTAC SMILES" --output-dir outputs/screening
"""

from __future__ import annotations

import argparse
import itertools
import shlex
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

METHODS = ("retrotac", "deeppsa", "rascore", "fsscore", "random")

SCREENING_COL = "screening_score"
RANK_COL = "screening_rank"

# `random` is not a scorer: it is an unscored control set, produced by
# `subsample_smiles.py` (a uniform sample of distinct molecules) rather than by
# `screen_candidates.py`. It carries no screening_score and no ranking, so
# every score-dependent statistic skips it while set-level ones (union,
# deduplication, overlap) include it. Its purpose is the null baseline: how
# much of the agreement between real methods is more than chance.
UNSCORED_METHODS = ("random",)

# What each method's screening_score means, for the report. Mirrors the
# per-method `score_description` in screen_candidates.py.
_SCORE_MEANING = {
    "retrotac": "Caruana-ensemble mean of the trained synthesizability target",
    "deeppsa": "P(easy to synthesize), softmax output `es` in [0, 1]",
    "rascore": "retrosynthetic-accessibility probability in [0, 1]",
    "fsscore": "raw RankNet score, unbounded",
    "random": "none -- uniform random control, not scored or ranked",
}


class MethodData:
    """One method's screening output: its top-N picks and (maybe) its full pool."""

    def __init__(self, method: str, top: pd.DataFrame, pool: Optional[pd.DataFrame],
                 top_path: Path, pool_path: Optional[Path], scored: bool = True) -> None:
        self.method = method
        self.top = top
        self.pool = pool
        self.top_path = top_path
        self.pool_path = pool_path
        #: False for a control set (see UNSCORED_METHODS): no score, no rank.
        self.scored = scored

    @property
    def has_pool(self) -> bool:
        return self.pool is not None


def load_methods(input_dir: Path, methods: Sequence[str], top_n: int,
                 smiles_col: str) -> List[MethodData]:
    """Load each method's `<method>_top<N>.csv` and optional all-scores pool.

    A method with no top-N CSV is skipped (warning on stderr) rather than
    failing the run, so this is usable while other screens are in flight.

    Raises:
        SystemExit: If no method could be loaded at all, or a loaded CSV lacks
            `smiles_col`/`screening_score` -- both signal the wrong directory
            or the wrong `--smiles-col`, where continuing would silently
            produce an empty aggregate.
    """
    loaded: List[MethodData] = []
    for method in methods:
        top_path = input_dir / f"{method}_top{top_n}.csv"
        pool_path = input_dir / f"{method}_all_scores.csv"
        if not top_path.is_file():
            print(f"warning: no {top_path.name} -- skipping {method}", file=sys.stderr)
            continue
        top = pd.read_csv(top_path)
        scored = method not in UNSCORED_METHODS
        # An unscored control legitimately has neither column; a scorer missing
        # either one means the wrong file or the wrong --smiles-col.
        required = (smiles_col, SCREENING_COL) if scored else (smiles_col,)
        for col in required:
            if col not in top.columns:
                raise SystemExit(
                    f"{top_path} has no {col!r} column (columns: {list(top.columns)})"
                )
        if not scored:
            top = top.drop_duplicates(subset=smiles_col, keep="first")
        pool = pd.read_csv(pool_path) if pool_path.is_file() else None
        if pool is not None and smiles_col not in pool.columns:
            raise SystemExit(f"{pool_path} has no {smiles_col!r} column")
        loaded.append(MethodData(method, top, pool, top_path,
                                 pool_path if pool is not None else None, scored=scored))
    if not loaded:
        raise SystemExit(
            f"no <method>_top{top_n}.csv found in {input_dir} -- check --input-dir "
            f"and --top-n (the filename encodes N)"
        )
    return loaded


def build_long_table(data: List[MethodData], smiles_col: str) -> pd.DataFrame:
    """One row per (SMILES, method) pick: method, score, rank, and extra columns.

    `method_score_name` records which of the method's own columns the score
    came from, so a reader cannot mistake the four `screening_score` values
    for one quantity.
    """
    frames = []
    for d in data:
        if d.scored:
            score = d.top[SCREENING_COL]
            # A row position is a rank only because the screen sorted by score.
            rank = d.top[RANK_COL] if RANK_COL in d.top.columns else np.arange(1, len(d.top) + 1)
        else:
            # NaN, not a row number: a uniform sample has no internal ordering,
            # and numbering it would invite reading rank 1 as "best".
            score = np.nan
            rank = np.nan
        frames.append(pd.DataFrame({
            smiles_col: d.top[smiles_col].values, "method": d.method,
            SCREENING_COL: score, "method_rank": rank,
        }))
    long = pd.concat(frames, ignore_index=True)
    long["score_meaning"] = long["method"].map(_SCORE_MEANING)
    return long.sort_values(["method", "method_rank"], kind="mergesort").reset_index(drop=True)


def build_unique_smiles(long: pd.DataFrame, smiles_col: str,
                        smiles_out_col: str) -> pd.DataFrame:
    """Deduplicate the union of the top-N sets into the ShallowTree input.

    One row per distinct SMILES, carrying which methods picked it and how many
    -- enough to trace a ShallowTree result back without re-joining, while the
    first column stays a plain SMILES column for the tool to read.
    """
    grouped = long.groupby(smiles_col, sort=False)
    scored_mask = ~long["method"].isin(UNSCORED_METHODS)
    n_scoring = (long[scored_mask].groupby(smiles_col)["method"].nunique()
                 .reindex(list(grouped.groups.keys())).fillna(0).astype(int))
    out = pd.DataFrame({
        smiles_out_col: list(grouped.groups.keys()),
        "n_methods": grouped["method"].nunique().values,
        # Excludes the control set, so a molecule that only came from `random`
        # is visibly distinct from one an actual scorer selected.
        "n_scoring_methods": n_scoring.values,
        "methods": grouped["method"].apply(lambda s: ";".join(sorted(set(s)))).values,
        # NaN for a control-only molecule: it was never ranked by anything.
        "best_method_rank": grouped["method_rank"].min().values,
    })
    # Consensus picks first, then by how highly any method ranked the molecule:
    # a reader scanning the top of the file sees the strongest candidates, and
    # a truncated ShallowTree run still covers them. Control-only molecules
    # sort last (zero scoring methods, NaN rank), which is also why they are
    # kept in the same file rather than split out -- ShallowTree should score
    # them blind, in one batch, or the comparison is not like-for-like.
    return out.sort_values(["n_scoring_methods", "best_method_rank"],
                           ascending=[False, True], kind="mergesort",
                           na_position="last").reset_index(drop=True)


def _describe(values: np.ndarray) -> Dict[str, float]:
    """count/mean/std/min/median/max plus the 1st and 99th percentiles."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {}
    p1, p50, p99 = np.percentile(finite, [1, 50, 99])
    return {"n": float(finite.size), "mean": float(finite.mean()),
            "std": float(finite.std(ddof=0)), "min": float(finite.min()),
            "p1": float(p1), "median": float(p50), "p99": float(p99),
            "max": float(finite.max())}


def overlap_matrix(data: List[MethodData], smiles_col: str) -> pd.DataFrame:
    """Pairwise top-N intersection sizes, with Jaccard above the diagonal.

    The diagonal holds each method's own top-N size.
    """
    sets = {d.method: set(d.top[smiles_col]) for d in data}
    names = [d.method for d in data]
    matrix = pd.DataFrame(index=names, columns=names, dtype=object)
    for a in names:
        for b in names:
            if a == b:
                matrix.loc[a, b] = f"{len(sets[a])}"
            else:
                inter = len(sets[a] & sets[b])
                union = len(sets[a] | sets[b])
                matrix.loc[a, b] = f"{inter} ({inter / union:.3f})" if union else "0"
    return matrix


def rank_correlations(data: List[MethodData], smiles_col: str
                      ) -> Tuple[Optional[pd.DataFrame], str]:
    """Spearman rho between methods' scores over the molecules they share.

    Computed on the full pools (`<method>_all_scores.csv`), not the top-N sets:
    correlating selections only would condition on the outcome and is mostly a
    measure of overlap. Needs at least two methods with a pool, and scipy.

    Returns:
        `(matrix, note)` -- `matrix` is None when the correlation could not be
        computed, and `note` always explains what was or wasn't done.
    """
    with_pool = [d for d in data if d.has_pool]
    if len(with_pool) < 2:
        return None, ("skipped: fewer than two methods have a <method>_all_scores.csv "
                      "(re-run screen_candidates.py with --save-all-scores)")
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return None, "skipped: scipy is not installed in this environment"

    merged: Optional[pd.DataFrame] = None
    for d in with_pool:
        frame = d.pool[[smiles_col, SCREENING_COL]].rename(columns={SCREENING_COL: d.method})
        frame = frame.drop_duplicates(subset=smiles_col, keep="first")
        merged = frame if merged is None else merged.merge(frame, on=smiles_col, how="inner")
    assert merged is not None
    names = [d.method for d in with_pool]
    if len(merged) < 3:
        return None, f"skipped: only {len(merged)} molecules common to every pool"

    matrix = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.product(names, repeat=2):
        x, y = merged[a].to_numpy(dtype=float), merged[b].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 3 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0:
            matrix.loc[a, b] = float(spearmanr(x[ok], y[ok]).statistic)
    return matrix, f"Spearman rho over the {len(merged)} molecules common to every pool"


def cross_method_percentiles(data: List[MethodData], smiles_col: str
                             ) -> Optional[pd.DataFrame]:
    """Where each method's picks land in every other method's score distribution.

    For method A's top-N, the median percentile those molecules occupy under
    method B's own scores over B's whole pool (100 = B's best). A high value
    off the diagonal means B would also rate A's picks highly even though it
    may not have selected them; a low one means the two methods disagree
    about what is synthesizable, which top-N overlap alone cannot show.

    Returns None when fewer than two methods have a pool.
    """
    with_pool = {d.method: d.pool for d in data if d.has_pool}
    if len(with_pool) < 2:
        return None
    names = [d.method for d in data]
    matrix = pd.DataFrame(index=names, columns=list(with_pool), dtype=float)
    for other, pool in with_pool.items():
        pool = pool[[smiles_col, SCREENING_COL]].dropna(subset=[SCREENING_COL])
        pool = pool.drop_duplicates(subset=smiles_col, keep="first")
        # Percentile of each molecule within this method's own score column.
        pct = pool[SCREENING_COL].rank(pct=True) * 100.0
        lookup = pd.Series(pct.values, index=pool[smiles_col].values)
        for d in data:
            vals = lookup.reindex(d.top[smiles_col]).dropna()
            if len(vals):
                matrix.loc[d.method, other] = float(vals.median())
    return matrix


def _matrix_block(title: str, matrix: pd.DataFrame, note: str = "",
                  float_fmt: str = "{:.3f}") -> List[str]:
    """Render a small square matrix as fixed-width report lines."""
    lines = [title, "-" * len(title)]
    if note:
        lines.append(f"  ({note})")
    formatted = matrix.copy()
    for col in formatted.columns:
        formatted[col] = [
            "" if (isinstance(v, float) and not np.isfinite(v)) or v is None or (isinstance(v, float) and pd.isna(v))
            else (float_fmt.format(v) if isinstance(v, float) else str(v))
            for v in formatted[col]
        ]
    width = max([len(str(i)) for i in formatted.index] +
                [len(str(c)) for c in formatted.columns] +
                [len(v) for col in formatted.columns for v in formatted[col]] + [4]) + 2
    header = " " * width + "".join(f"{c:>{width}}" for c in formatted.columns)
    lines.append(header)
    for idx, row in formatted.iterrows():
        lines.append(f"{idx:<{width}}" + "".join(f"{v:>{width}}" for v in row))
    return lines


def write_report(path: Path, args: argparse.Namespace, data: List[MethodData],
                 long: pd.DataFrame, unique: pd.DataFrame, smiles_col: str,
                 unique_path: Path, top_path: Path) -> None:
    """Write `aggregation_report.txt`."""
    lines: List[str] = []
    add = lines.append

    add("=" * 78)
    add("Screening aggregation report")
    add("=" * 78)
    add("")
    add(f"generated (UTC) : {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    add(f"host            : {socket.gethostname()}")
    add(f"python          : {sys.version.split()[0]}")
    add(f"command         : {shlex.join(sys.argv)}")
    add(f"input dir       : {args.input_dir}")
    add(f"methods         : {', '.join(d.method for d in data)}")
    add(f"top N per method: {args.top_n}")
    add("")

    add("Sources")
    add("-------")
    for d in data:
        pool = f"{len(d.pool)} scored molecules" if d.has_pool else "no all-scores file"
        add(f"  {d.method:<9} top-N: {d.top_path.name} ({len(d.top)} rows); pool: {pool}")
    add("")

    add("Per-method score distribution")
    add("-----------------------------")
    add("  Each method's screening_score is on its own scale -- compare ranks and")
    add("  overlap across methods, never the raw numbers.")
    for d in data:
        add("")
        add(f"  {d.method} -- {_SCORE_MEANING.get(d.method, 'see screen_candidates.py')}")
        if not d.scored:
            add(f"    {len(d.top)} molecules, uniform random sample "
                f"(subsample_smiles.py), no score to summarize")
            continue
        if d.has_pool:
            pool_scores = d.pool[SCREENING_COL].to_numpy(dtype=float)
            stats = _describe(pool_scores)
            n_nan = int(np.isnan(pool_scores).sum())
            if stats:
                add(f"    pool  : n={int(stats['n'])} (NaN: {n_nan})  "
                    f"min={stats['min']:.4f}  median={stats['median']:.4f}  "
                    f"max={stats['max']:.4f}  mean={stats['mean']:.4f}+-{stats['std']:.4f}")
                add(f"            p1={stats['p1']:.4f}  p99={stats['p99']:.4f}")
        sel = _describe(d.top[SCREENING_COL].to_numpy(dtype=float))
        if sel:
            add(f"    top {len(d.top)}: min={sel['min']:.4f} (cutoff)  "
                f"median={sel['median']:.4f}  max={sel['max']:.4f} (best)")
        if d.has_pool and sel:
            pool_scores = d.pool[SCREENING_COL].to_numpy(dtype=float)
            finite = pool_scores[np.isfinite(pool_scores)]
            if finite.size:
                frac = 100.0 * float((finite >= sel["min"]).sum()) / finite.size
                add(f"    cutoff is the top {frac:.3f}% of this method's pool")
    add("")

    lines.extend(_matrix_block(
        f"Top-{args.top_n} overlap (intersection size, Jaccard in parentheses)",
        overlap_matrix(data, smiles_col),
        note="diagonal = that method's own top-N size",
    ))
    add("")

    corr, corr_note = rank_correlations(data, smiles_col)
    if corr is not None:
        lines.extend(_matrix_block("Cross-method rank correlation", corr, note=corr_note))
    else:
        add("Cross-method rank correlation")
        add("-" * 28)
        add(f"  {corr_note}")
    add("")

    pct = cross_method_percentiles(data, smiles_col)
    if pct is not None:
        lines.extend(_matrix_block(
            "Median percentile of each method's picks under the other methods",
            pct,
            note="rows = whose top-N; columns = whose score scale; 100 = that method's best",
            float_fmt="{:.1f}",
        ))
        # A median over two molecules reads like a median over a hundred unless
        # the support is stated. It matters most for a control set drawn from a
        # different pool than the one the methods scored.
        for d in data:
            found = {}
            for other in data:
                if not other.has_pool:
                    continue
                pool_smiles = set(other.pool[smiles_col])
                found[other.method] = len(set(d.top[smiles_col]) & pool_smiles)
            if found and min(found.values()) < len(d.top):
                add(f"  support for the {d.method} row: " +
                    ", ".join(f"{k}={v}/{len(d.top)}" for k, v in found.items()) +
                    " molecules present in that pool")
        add("")

    add("Consensus")
    add("---------")
    counts = unique["n_methods"].value_counts().sort_index(ascending=False)
    scorers = [d.method for d in data if d.scored]
    controls = [d.method for d in data if not d.scored]
    add(f"  union of all sets : {len(unique)} distinct SMILES "
        f"(of {len(long)} picks across {len(data)} set(s))")
    add(f"  scoring methods   : {', '.join(scorers) if scorers else 'none'}")
    if controls:
        add(f"  unscored controls : {', '.join(controls)} "
            f"(counted in the union and deduplicated, excluded from every "
            f"score-based statistic above)")
        n_control_only = int((unique["n_scoring_methods"] == 0).sum())
        add(f"  control-only      : {n_control_only} SMILES no scoring method selected")
    for k, n in counts.items():
        add(f"  in {k} set(s)        : {n}")
    multi = unique[unique["n_methods"] > 1]
    if len(multi):
        add("")
        add(f"  molecules selected by more than one method ({len(multi)}), "
            "best rank any method gave them:")
        for _, row in multi.head(args.report_consensus_rows).iterrows():
            smi = row[args.smiles_out_col]
            smi = smi if len(smi) <= 70 else smi[:67] + "..."
            rank = row["best_method_rank"]
            rank_str = "unranked" if pd.isna(rank) else f"rank {int(rank)}"
            add(f"    [{row['methods']}] {rank_str}  {smi}")
        if len(multi) > args.report_consensus_rows:
            add(f"    ... and {len(multi) - args.report_consensus_rows} more "
                f"(see {unique_path.name})")
    else:
        add("")
        add("  no molecule was selected by more than one method -- the methods")
        add("  disagree completely at this cut depth; see the correlation matrix")
        add("  above for whether they disagree about the pool as a whole, or only")
        add("  about its extreme tail.")
    add("")

    add("Outputs")
    add("-------")
    add(f"  ShallowTree input : {unique_path} "
        f"({len(unique)} unique SMILES; column {args.smiles_out_col!r})")
    add(f"  top candidates    : {top_path} ({len(long)} rows, long format)")
    add(f"  this report       : {path}")
    add("")

    path.write_text("\n".join(lines))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for one aggregation run."""
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input-dir", type=Path, default=Path("outputs/screening"),
                    help="directory holding <method>_top<N>.csv / <method>_all_scores.csv")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="where to write the aggregate (default: --input-dir)")
    ap.add_argument("--methods", default=",".join(METHODS),
                    help="comma-separated methods to aggregate; missing ones are skipped")
    ap.add_argument("--top-n", type=int, default=100,
                    help="N in <method>_top<N>.csv (the filename encodes it)")
    ap.add_argument("--smiles-col", default="PROTAC SMILES",
                    help="SMILES column name in the screening CSVs")
    ap.add_argument("--smiles-out-col", default="smiles",
                    help="SMILES column name written to the ShallowTree input CSV")
    ap.add_argument("--wide", action="store_true",
                    help="also write top_candidates_wide.csv: one score column per "
                         "method (NaN where a method did not select the molecule)")
    ap.add_argument("--report-consensus-rows", type=int, default=25,
                    help="how many multi-method molecules to list in the report")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Load every method's output, write the two CSVs and the report."""
    args = parse_args(argv)
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    data = load_methods(args.input_dir, methods, args.top_n, args.smiles_col)
    long = build_long_table(data, args.smiles_col)
    unique = build_unique_smiles(long, args.smiles_col, args.smiles_out_col)

    unique_path = output_dir / "unique_smiles.csv"
    top_path = output_dir / "top_candidates.csv"
    report_path = output_dir / "aggregation_report.txt"

    unique.to_csv(unique_path, index=False)
    long.to_csv(top_path, index=False)
    if args.wide:
        wide = long.pivot_table(index=args.smiles_col, columns="method",
                                values=SCREENING_COL, aggfunc="first")
        wide.to_csv(output_dir / "top_candidates_wide.csv")
    write_report(report_path, args, data, long, unique, args.smiles_col,
                 unique_path, top_path)

    print(f"aggregated {len(data)} method(s): {len(long)} picks -> "
          f"{len(unique)} unique SMILES")
    print(f"  {unique_path}\n  {top_path}\n  {report_path}")


if __name__ == "__main__":
    main()
