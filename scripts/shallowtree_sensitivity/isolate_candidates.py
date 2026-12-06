"""isolate_candidates.py

Pick a small, stratified panel of PROTACs from a RetroTAC prediction file, for
use in a ShallowTree sensitivity study.

The default panel is 100 molecules in four strata of 25:

    low          non-macrocycles, prediction in the bottom tier
    medium       non-macrocycles, prediction in the middle tier
    high         non-macrocycles, prediction in the top tier
    macrocycle   macrocycles, preferentially from the low tier

Steps
-----
1. Read the CSV, drop rows with no prediction, keep the first occurrence of each
   PROTAC SMILES (duplicates would otherwise be over-represented).
2. Assign tiers from quantiles of ``prediction`` over the deduplicated set. The
   default ``--tier-quantiles 0.3333 0.6667`` gives tertiles.
3. Flag macrocycles with RDKit: largest SSSR ring >= ``--macrocycle-min-ring``
   atoms (default 12). Runs in parallel over ``--n-jobs`` workers; SMILES that
   fail to parse are excluded from every stratum.
4. Sample the macrocycle stratum first, uniformly from low-tier macrocycles,
   topping up from medium then high tiers if the low tier is too small.
5. Sample low/medium/high uniformly from the *non*-macrocycles of each tier, so
   the four strata are disjoint.

All randomness comes from one ``numpy.random.default_rng(--seed)``, so the same
input and arguments reproduce the same panel.

Outputs (in ``--output-dir``)
-----------------------------
    candidates.csv   selected molecules, every input column, plus candidate_id,
                     stratum, prediction_tier, is_macrocycle, max_ring_size
    report.txt       arguments, tier thresholds, population counts, per-stratum
                     summary

Example
-------
    python scripts/shallowtree_sensitivity/isolate_candidates.py \\
        --input outputs/negative_data/predictions.csv \\
        --output-dir outputs/shallowtree_sensitivity --seed 42 --n-jobs 16

Any environment with pandas + RDKit works, e.g. ``apptainer/inference.sif``.
"""

from __future__ import annotations

import argparse
import datetime as dt
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

TIERS = ("low", "medium", "high")
_MIN_RING = 12


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stratified selection of candidate molecules by RetroTAC prediction.")
    p.add_argument("--input", type=Path,
                   default=Path("outputs/negative_data/predictions.csv"),
                   help="prediction CSV (default: %(default)s)")
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/shallowtree_sensitivity"),
                   help="output directory (default: %(default)s)")
    p.add_argument("--smiles-col", default="PROTAC SMILES",
                   help="column holding the molecule SMILES (default: %(default)s)")
    p.add_argument("--prediction-col", default="prediction",
                   help="column holding the RetroTAC score (default: %(default)s)")
    p.add_argument("--n-per-stratum", type=int, default=25,
                   help="molecules per stratum (default: %(default)s)")
    p.add_argument("--tier-quantiles", type=float, nargs=2, default=(1 / 3, 2 / 3),
                   metavar=("LOW_Q", "HIGH_Q"),
                   help="prediction quantiles splitting low/medium/high")
    p.add_argument("--macrocycle-min-ring", type=int, default=_MIN_RING,
                   help="smallest ring size counted as a macrocycle (default: %(default)s)")
    p.add_argument("--n-jobs", type=int, default=8,
                   help="worker processes for RDKit ring analysis (default: %(default)s)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed (default: %(default)s)")
    return p.parse_args()


def max_ring_size(smiles: str) -> int:
    """Largest SSSR ring size of ``smiles``; -1 if RDKit cannot parse it, 0 if acyclic."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return -1
    rings = mol.GetRingInfo().AtomRings()
    return max((len(r) for r in rings), default=0)


def ring_sizes(smiles: list[str], n_jobs: int) -> np.ndarray:
    if n_jobs > 1 and len(smiles) > 1000:
        with Pool(n_jobs) as pool:
            sizes = pool.map(max_ring_size, smiles, chunksize=512)
    else:
        sizes = [max_ring_size(s) for s in smiles]
    return np.asarray(sizes, dtype=np.int32)


def load_population(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    """Read the input CSV, deduplicate by SMILES, and annotate tier / macrocycle."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    df = pd.read_csv(args.input)
    for col in (args.smiles_col, args.prediction_col):
        if col not in df.columns:
            raise SystemExit(f"column {col!r} not in {args.input} "
                             f"(have: {list(df.columns)})")

    stats = {"rows_read": len(df)}
    df = df[df[args.prediction_col].notna() & df[args.smiles_col].notna()]
    stats["rows_with_prediction"] = len(df)
    df = df.drop_duplicates(subset=args.smiles_col, keep="first").reset_index(drop=True)
    stats["distinct_molecules"] = len(df)

    lo_q, hi_q = sorted(args.tier_quantiles)
    lo, hi = df[args.prediction_col].quantile([lo_q, hi_q]).tolist()
    stats["tier_quantiles"] = (lo_q, hi_q)
    stats["tier_thresholds"] = (lo, hi)
    df["prediction_tier"] = np.where(
        df[args.prediction_col] <= lo, "low",
        np.where(df[args.prediction_col] <= hi, "medium", "high"))

    df["max_ring_size"] = ring_sizes(df[args.smiles_col].tolist(), args.n_jobs)
    stats["unparseable_smiles"] = int((df["max_ring_size"] < 0).sum())
    df = df[df["max_ring_size"] >= 0].reset_index(drop=True)
    df["is_macrocycle"] = df["max_ring_size"] >= args.macrocycle_min_ring
    stats["population"] = len(df)
    stats["macrocycles"] = int(df["is_macrocycle"].sum())
    return df, stats


def sample(idx: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw up to ``n`` positions from ``idx`` uniformly, without replacement."""
    if n <= 0 or idx.size == 0:
        return np.empty(0, dtype=idx.dtype)
    k = min(n, idx.size)
    return rng.choice(idx, size=k, replace=False)


def select(df: pd.DataFrame, args: argparse.Namespace,
           rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Build the panel: macrocycles first (low tier preferred), then the three tiers."""
    n = args.n_per_stratum
    macro = df.index[df["is_macrocycle"]].to_numpy()
    tier_of = df["prediction_tier"].to_numpy()

    picked_macro: list[np.ndarray] = []
    per_tier_macro: dict[str, int] = {}
    remaining = n
    for tier in TIERS:  # low first, so low-prediction macrocycles are preferred
        pool = macro[tier_of[macro] == tier]
        drawn = sample(pool, remaining, rng)
        per_tier_macro[tier] = int(drawn.size)
        picked_macro.append(drawn)
        remaining -= drawn.size
        if remaining == 0:
            break
    macro_idx = np.concatenate(picked_macro) if picked_macro else np.empty(0, dtype=int)

    chosen = {"macrocycle": macro_idx}
    non_macro = df.index[~df["is_macrocycle"]].to_numpy()
    for tier in TIERS:
        pool = non_macro[tier_of[non_macro] == tier]
        chosen[tier] = sample(pool, n, rng)

    frames = []
    for stratum in ("low", "medium", "high", "macrocycle"):
        sub = df.loc[chosen[stratum]].copy()
        sub["stratum"] = stratum
        frames.append(sub)
    out = pd.concat(frames).reset_index(drop=True)
    out.insert(0, "candidate_id", [f"cand_{i:03d}" for i in range(len(out))])

    info = {
        "requested_per_stratum": n,
        "selected": {s: int(len(v)) for s, v in chosen.items()},
        "macrocycle_tier_breakdown": per_tier_macro,
        "pool_sizes": {
            **{f"non_macrocycle_{t}": int((tier_of[non_macro] == t).sum()) for t in TIERS},
            **{f"macrocycle_{t}": int((tier_of[macro] == t).sum()) for t in TIERS},
        },
    }
    return out, info


def write_report(path: Path, args: argparse.Namespace, stats: dict, info: dict,
                 panel: pd.DataFrame) -> None:
    pred = args.prediction_col
    lines = [
        "ShallowTree sensitivity -- candidate isolation report",
        "=" * 52,
        f"generated       : {dt.datetime.now().isoformat(timespec='seconds')}",
        f"input           : {args.input}",
        f"seed            : {args.seed}",
        f"smiles column   : {args.smiles_col}",
        f"score column    : {pred}",
        f"macrocycle rule : largest SSSR ring >= {args.macrocycle_min_ring} atoms",
        "",
        "input population",
        "-" * 52,
        f"rows read                : {stats['rows_read']}",
        f"rows with a prediction   : {stats['rows_with_prediction']}",
        f"distinct SMILES          : {stats['distinct_molecules']}",
        f"unparseable SMILES       : {stats['unparseable_smiles']} (excluded)",
        f"usable population        : {stats['population']}",
        f"macrocycles in it        : {stats['macrocycles']}",
        "",
        "tier definition",
        "-" * 52,
        f"quantiles  : low <= q{stats['tier_quantiles'][0]:.4f}, "
        f"high > q{stats['tier_quantiles'][1]:.4f}",
        f"thresholds : low <= {stats['tier_thresholds'][0]:.6f} < medium <= "
        f"{stats['tier_thresholds'][1]:.6f} < high",
        "",
        "candidate pools",
        "-" * 52,
    ]
    for key, val in info["pool_sizes"].items():
        lines.append(f"{key:<26}: {val}")
    lines += [
        "",
        "selection",
        "-" * 52,
        f"requested per stratum : {info['requested_per_stratum']}",
    ]
    for stratum, count in info["selected"].items():
        lines.append(f"{stratum:<22}: {count}")
    lines.append(f"total                 : {len(panel)}")
    lines += [
        "",
        "macrocycle stratum, by prediction tier (low preferred)",
        "-" * 52,
    ]
    for tier, count in info["macrocycle_tier_breakdown"].items():
        lines.append(f"{tier:<22}: {count}")

    lines += ["", "prediction statistics per stratum", "-" * 52]
    summary = panel.groupby("stratum")[pred].agg(["count", "min", "mean", "median", "max"])
    lines.append(summary.round(4).to_string())

    if "uncertainty" in panel.columns:
        lines += ["", "uncertainty statistics per stratum", "-" * 52]
        unc = panel.groupby("stratum")["uncertainty"].agg(
            ["count", "min", "mean", "median", "max"])
        lines.append(unc.round(4).to_string())

    lines += ["", "ring size per stratum", "-" * 52]
    rings = panel.groupby("stratum")["max_ring_size"].agg(["min", "median", "max"])
    lines.append(rings.to_string())

    if "source_file" in panel.columns:
        lines += ["", "source_file counts", "-" * 52,
                  panel["source_file"].value_counts().to_string()]

    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, stats = load_population(args)
    panel, info = select(df, args, rng)

    csv_path = args.output_dir / "candidates.csv"
    report_path = args.output_dir / "report.txt"
    panel.to_csv(csv_path, index=False)
    write_report(report_path, args, stats, info, panel)

    print(f"population : {stats['population']} molecules "
          f"({stats['macrocycles']} macrocycles)")
    for stratum, count in info["selected"].items():
        print(f"  {stratum:<12}: {count}")
    print(f"selected   : {len(panel)} -> {csv_path}")
    print(f"report     : {report_path}")


if __name__ == "__main__":
    main()
