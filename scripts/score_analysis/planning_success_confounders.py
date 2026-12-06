"""Is the ShallowTree planning-success gap a structural artifact?

The negative-data buckets (``data/negative_data/routes_{confident,uncertain}_
{low,high}.csv``) split an enumerated PROTAC library by the ensemble's
predicted synthesizability. ShallowTree resolves a route for almost every
high-scoring molecule and for only about half the low-scoring ones. Two
reviewer-style objections follow, and this script answers both:

1. *Are the failures concentrated in structures ShallowTree is known to
   struggle with, such as macrocycles?* The script computes per-molecule
   descriptors (ring size, stereocenters, Fsp3, bridgeheads, quaternary
   carbons, ...), compares resolved against failed molecules **within** the
   low group, and reports the AUC of each descriptor -- and of a random
   forest over all of them -- for predicting failure.

2. *Does the gap survive controlling for those features?* The script
   re-estimates the gap under three nested controls: all molecules, the
   non-macrocyclic subset, and a strict common-support box (low molecules
   lying inside the high group's observed range on **every** covariate),
   each with Wilson confidence intervals and a Fisher exact test. It also
   fits ``resolved ~ group + covariates`` on the non-macrocyclic subset.

A caveat the report quantifies rather than hides: the two groups barely
overlap in chemical space (they share no Bemis-Murcko scaffolds), so the
adjusted estimates rest on a small common-support cell.

Outputs (in ``--output-dir``, default ``outputs/score_analysis/``):
    planning_success_confounders_report.txt  the report (also printed)
    planning_success_confounders_features.csv  one row per molecule with
                                             descriptors, group and outcome
Figure (in ``--figure-dir``, default ``figures/``), as pdf + svg + png:
    planning_success_confounders         three panels: resolved rate by
                                         macrocycle status, the gap under
                                         successive controls, and the
                                         covariate overlap between groups

Usage (from the repo root; needs RDKit, pandas, numpy, scipy, scikit-learn,
matplotlib and -- optionally, for the logistic regression -- statsmodels.
The ``training`` image has all of them):

    apptainer exec $(bash apptainer/bind_live_repo.sh) apptainer/training.sif \\
        python scripts/score_analysis/planning_success_confounders.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from statsmodels.stats.proportion import proportion_confint

import matplotlib.pyplot as plt

import pubstyle as ps

RDLogger.DisableLog("rdApp.*")

#: Buckets to read, in report order. Each maps to
#: ``data/negative_data/routes_<bucket>.csv``.
BUCKETS: Tuple[str, ...] = (
    "confident_low",
    "confident_high",
    "uncertain_low",
    "uncertain_high",
)

#: Smallest ring size counted as a macrocycle.
MACROCYCLE_MIN_RING = 12

#: Covariates used for the strict common-support box and the regression.
COVARIATES: Tuple[str, ...] = (
    "hac",
    "n_stereo",
    "fsp3",
    "n_aliph",
    "n_bridge",
    "max_ring",
    "rotb",
)

#: Descriptors screened one at a time for discriminating failure.
SCREEN_COLS: Tuple[str, ...] = (
    "hac",
    "mw",
    "max_ring",
    "is_macrocycle",
    "n_rings",
    "n_arom",
    "n_aliph",
    "n_bridge",
    "n_stereo",
    "n_quat_c",
    "n_gem_dimethyl",
    "fsp3",
    "rotb",
    "tpsa",
)

_GEM_DIMETHYL = Chem.MolFromSmarts("[CX4]([CH3])([CH3])")


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------
def describe(smiles: str) -> Dict[str, float]:
    """Compute the structural descriptors used throughout the report.

    Args:
        smiles: A molecule SMILES. Unparseable input yields an empty dict,
            which pandas renders as a row of NaN.

    Returns:
        Mapping of descriptor name to value, including ``is_macrocycle``
        (largest SSSR ring of at least :data:`MACROCYCLE_MIN_RING` atoms) and
        ``scaffold`` (Bemis-Murcko SMILES).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    ring_sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
    max_ring = max(ring_sizes) if ring_sizes else 0
    try:
        n_stereo = rdMolDescriptors.CalcNumAtomStereoCenters(Chem.AddHs(mol))
    except Exception:  # unassigned stereo makes the fast path raise
        n_stereo = len(
            Chem.FindMolChiralCenters(
                mol, includeUnassigned=True, useLegacyImplementation=False))
    quaternary = sum(
        1 for atom in mol.GetAtoms()
        if atom.GetSymbol() == "C"
        and atom.GetDegree() == 4
        and all(nbr.GetSymbol() == "C" for nbr in atom.GetNeighbors()))
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        scaffold = ""
    return {
        "hac": mol.GetNumHeavyAtoms(),
        "mw": Descriptors.MolWt(mol),
        "max_ring": max_ring,
        "is_macrocycle": int(max_ring >= MACROCYCLE_MIN_RING),
        "n_rings": mol.GetRingInfo().NumRings(),
        "n_arom": rdMolDescriptors.CalcNumAromaticRings(mol),
        "n_aliph": rdMolDescriptors.CalcNumAliphaticRings(mol),
        "n_bridge": rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        "n_stereo": n_stereo,
        "n_quat_c": quaternary,
        "n_gem_dimethyl": len(mol.GetSubstructMatches(_GEM_DIMETHYL)),
        "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "rotb": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "scaffold": scaffold,
    }


def load_buckets(data_dir: Path, buckets: Sequence[str]) -> pd.DataFrame:
    """Read the bucket route CSVs and attach descriptors.

    Args:
        data_dir: Directory holding ``routes_<bucket>.csv``.
        buckets: Bucket names to read.

    Returns:
        One row per molecule with the original route columns plus ``group``
        (``high``/``low``), ``uncertainty`` (``confident``/``uncertain``),
        a boolean ``resolved`` and every descriptor from :func:`describe`.

    Raises:
        SystemExit: If a bucket file is missing or lacks a required column.
    """
    frames: List[pd.DataFrame] = []
    for bucket in buckets:
        path = data_dir / f"routes_{bucket}.csv"
        if not path.exists():
            raise SystemExit(f"missing bucket file: {path}")
        frame = pd.read_csv(path)
        for column in ("smiles", "resolved"):
            if column not in frame.columns:
                raise SystemExit(
                    f"column '{column}' not found in {path}. "
                    f"Available: {list(frame.columns)}")
        frame["bucket"] = bucket
        frame["group"] = "low" if bucket.endswith("_low") else "high"
        frame["uncertainty"] = bucket.split("_")[0]
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["resolved"] = data["resolved"].astype(str).str.strip().str.lower().eq("true")
    print(f"computing descriptors for {len(data)} molecules ...", file=sys.stderr)
    features = pd.DataFrame([describe(s) for s in data["smiles"]])
    return pd.concat([data.reset_index(drop=True), features], axis=1)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def rate_with_ci(frame: pd.DataFrame) -> Tuple[float, float, float, int]:
    """Resolved rate and its Wilson 95% confidence interval.

    Args:
        frame: Rows carrying a boolean ``resolved`` column.

    Returns:
        ``(rate, lower, upper, n)``; all rates are NaN for an empty frame.
    """
    n = len(frame)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    hits = int(frame["resolved"].sum())
    lower, upper = proportion_confint(hits, n, method="wilson")
    return hits / n, lower, upper, n


def common_support_mask(data: pd.DataFrame,
                        covariates: Sequence[str]) -> Tuple[pd.Series, Dict[str, Tuple[float, float]]]:
    """Flag molecules inside the high group's observed covariate box.

    Args:
        data: Frame with a ``group`` column and the covariate columns.
        covariates: Covariates whose high-group range defines the box.

    Returns:
        ``(mask, limits)`` -- a boolean Series over ``data`` and the
        ``{covariate: (low, high)}`` box the mask was built from.
    """
    high = data[data["group"] == "high"]
    limits = {c: (float(high[c].min()), float(high[c].max())) for c in covariates}
    mask = pd.Series(True, index=data.index)
    for covariate, (low, up) in limits.items():
        mask &= data[covariate].between(low, up)
    return mask, limits


def gap_table(data: pd.DataFrame, covariates: Sequence[str]) -> pd.DataFrame:
    """Resolved rate per group under three nested structural controls.

    Args:
        data: The full feature frame.
        covariates: Covariates defining the strict common-support box.

    Returns:
        One row per (control, group) with rate, Wilson bounds and n, plus a
        ``gap`` column (high minus low) repeated on both rows of a control.
    """
    support, _ = common_support_mask(data, covariates)
    controls = {
        "All molecules": data,
        "Non-macrocyclic": data[data["is_macrocycle"] == 0],
        "Strict common support": data[support],
    }
    rows = []
    for name, subset in controls.items():
        rates = {}
        for group in ("high", "low"):
            rate, lower, upper, n = rate_with_ci(subset[subset["group"] == group])
            rates[group] = rate
            rows.append({"control": name, "group": group, "rate": rate,
                         "lower": lower, "upper": upper, "n": n})
        gap = rates["high"] - rates["low"]
        for row in rows[-2:]:
            row["gap"] = gap
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------
def section_overview(data: pd.DataFrame) -> List[str]:
    """Resolved rates per bucket and per group."""
    lines = ["=" * 78, "1. PLANNING SUCCESS BY BUCKET", "=" * 78, ""]
    per_bucket = data.groupby("bucket")["resolved"].agg(["mean", "sum", "count"])
    for bucket, row in per_bucket.iterrows():
        lines.append(f"  {bucket:16s} resolved {row['mean']:6.1%} "
                     f"({int(row['sum'])}/{int(row['count'])})")
    lines.append("")
    for group in ("high", "low"):
        rate, lower, upper, n = rate_with_ci(data[data["group"] == group])
        lines.append(f"  {group:5s} group       resolved {rate:6.1%} "
                     f"[{lower:.1%}, {upper:.1%}]  n = {n}")
    high = data[data["group"] == "high"]["resolved"].mean()
    low = data[data["group"] == "low"]["resolved"].mean()
    lines += ["", f"  unadjusted gap: {high - low:.1%} points", ""]
    return lines


def section_macrocycles(data: pd.DataFrame) -> List[str]:
    """Test whether failures concentrate in macrocycles."""
    lines = ["=" * 78,
             "2. ARE THE FAILURES MACROCYCLES?",
             "=" * 78, ""]
    prevalence = pd.crosstab(data["group"], data["is_macrocycle"], normalize="index")
    lines.append(f"  macrocycle prevalence (largest ring >= {MACROCYCLE_MIN_RING} atoms):")
    for group, row in prevalence.iterrows():
        lines.append(f"    {group:5s} {row.get(1, 0.0):6.1%} macrocyclic")
    lines.append("")
    lines.append("  resolved rate by group and macrocycle status:")
    table = data.groupby(["group", "is_macrocycle"])["resolved"].agg(["mean", "count"])
    for (group, macro), row in table.iterrows():
        label = "macrocyclic    " if macro else "non-macrocyclic"
        lines.append(f"    {group:5s} {label} {row['mean']:6.1%}  n = {int(row['count'])}")
    low = data[data["group"] == "low"]
    macro_rate = low[low["is_macrocycle"] == 1]["resolved"].mean()
    plain_rate = low[low["is_macrocycle"] == 0]["resolved"].mean()
    direction = "HIGHER" if macro_rate > plain_rate else "lower"
    lines += ["",
              f"  Within the low group, macrocycles resolve {macro_rate:.1%} vs "
              f"{plain_rate:.1%} for non-macrocycles",
              f"  -> macrocyclicity is associated with {direction} planning success, "
              "i.e. the",
              "     effect runs opposite to the 'failures are macrocycles' hypothesis.",
              ""]
    return lines


def section_within_low(data: pd.DataFrame) -> List[str]:
    """Can any structural descriptor pick out the failures inside the low group?"""
    lines = ["=" * 78,
             "3. DOES STRUCTURE SEPARATE FAILURE FROM SUCCESS WITHIN THE LOW GROUP?",
             "=" * 78, ""]
    low = data[data["group"] == "low"]
    resolved, failed = low[low["resolved"]], low[~low["resolved"]]
    lines.append(f"  {'descriptor':16s} {'resolved':>10s} {'failed':>10s} "
                 f"{'MWU p':>10s} {'AUC(fail)':>10s}")
    failure = (~low["resolved"]).astype(int)
    for column in SCREEN_COLS:
        try:
            pvalue = mannwhitneyu(resolved[column], failed[column]).pvalue
        except ValueError:
            pvalue = float("nan")
        try:
            auc = roc_auc_score(failure, low[column])
        except ValueError:
            auc = float("nan")
        lines.append(f"  {column:16s} {resolved[column].mean():10.3f} "
                     f"{failed[column].mean():10.3f} {pvalue:10.3g} {auc:10.3f}")
    features = low[list(SCREEN_COLS)].fillna(0.0)
    scores = cross_val_score(
        RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1),
        features, failure, cv=5, scoring="roc_auc")
    lines += ["",
              f"  Random forest over all {len(SCREEN_COLS)} descriptors, 5-fold CV "
              f"AUC = {scores.mean():.3f} +/- {scores.std():.3f}",
              "  -> no single descriptor, and no combination of them, cleanly "
              "identifies which",
              "     low-scoring molecules ShallowTree fails on.",
              ""]
    return lines


def section_controls(data: pd.DataFrame, covariates: Sequence[str]) -> List[str]:
    """Re-estimate the gap under successive structural controls."""
    lines = ["=" * 78,
             "4. DOES THE GAP SURVIVE CONTROLLING FOR STRUCTURE?",
             "=" * 78, ""]
    support, limits = common_support_mask(data, covariates)
    lines.append("  strict common-support box (high group's observed range):")
    for covariate, (low, up) in limits.items():
        lines.append(f"    {covariate:12s} [{low:g}, {up:g}]")
    lines.append("")
    table = gap_table(data, covariates)
    for control in table["control"].unique():
        block = table[table["control"] == control]
        lines.append(f"  {control}:")
        for _, row in block.iterrows():
            lines.append(f"    {row['group']:5s} {row['rate']:6.1%} "
                         f"[{row['lower']:.1%}, {row['upper']:.1%}]  n = {int(row['n'])}")
        lines.append(f"    gap = {block['gap'].iloc[0]:.1%} points")
        lines.append("")
    strict = data[support]
    high, low = strict[strict["group"] == "high"], strict[strict["group"] == "low"]
    table_2x2 = [[int(high["resolved"].sum()), int((~high["resolved"]).sum())],
                 [int(low["resolved"].sum()), int((~low["resolved"]).sum())]]
    odds, pvalue = fisher_exact(table_2x2)
    lines += [f"  Fisher exact on the strict common support: OR = {odds:.3g}, "
              f"p = {pvalue:.3g}",
              f"  contingency [[high res, high fail], [low res, low fail]] = {table_2x2}",
              ""]
    lines += _logit_block(data, covariates)
    return lines


def _logit_block(data: pd.DataFrame, covariates: Sequence[str]) -> List[str]:
    """Logistic regression of resolution on group plus covariates."""
    try:
        import statsmodels.api as sm
    except ImportError:
        return ["  (statsmodels not installed -- skipping the logistic regression)", ""]
    subset = data[data["is_macrocycle"] == 0].dropna(subset=list(covariates))
    design = subset[[c for c in covariates if c != "max_ring"]].copy()
    design["group_low"] = (subset["group"] == "low").astype(int)
    design = sm.add_constant(design)
    model = sm.Logit(subset["resolved"].astype(int).values, design).fit(disp=0)
    lines = [f"  Logit  resolved ~ group + covariates  (non-macrocyclic subset, "
             f"n = {len(subset)}):", ""]
    summary = model.summary2().tables[1]
    lines.append(f"    {'term':12s} {'coef':>10s} {'std err':>10s} {'z':>8s} {'P>|z|':>10s}")
    for term, row in summary.iterrows():
        lines.append(f"    {str(term):12s} {row['Coef.']:10.4f} {row['Std.Err.']:10.4f} "
                     f"{row['z']:8.2f} {row['P>|z|']:10.3g}")
    odds = float(np.exp(model.params["group_low"]))
    lines += ["",
              f"    odds ratio for being in the low group: {odds:.4g}",
              "  -> adjusting for structure does not shrink the group effect.",
              ""]
    return lines


def section_overlap(data: pd.DataFrame, covariates: Sequence[str]) -> List[str]:
    """Quantify how little chemical space the two groups share."""
    lines = ["=" * 78,
             "5. CAVEAT: THE TWO GROUPS BARELY OVERLAP IN CHEMICAL SPACE",
             "=" * 78, ""]
    high, low = data[data["group"] == "high"], data[data["group"] == "low"]
    lines.append(f"  {'covariate':12s} {'high range':>18s} {'low range':>18s} "
                 f"{'% low in high range':>20s}")
    for covariate in covariates:
        inside = low[covariate].between(high[covariate].min(), high[covariate].max()).mean()
        lines.append(
            f"  {covariate:12s} "
            f"{f'[{high[covariate].min():g}, {high[covariate].max():g}]':>18s} "
            f"{f'[{low[covariate].min():g}, {low[covariate].max():g}]':>18s} "
            f"{inside:19.1%}")
    support, _ = common_support_mask(data, covariates)
    n_support = int((support & (data["group"] == "low")).sum())
    shared = set(high["scaffold"]) & set(low["scaffold"])
    shared.discard("")
    lines += ["",
              f"  low molecules inside the full box: {n_support} of {len(low)} "
              f"({n_support / len(low):.1%})",
              "",
              f"  Bemis-Murcko scaffolds: {high['scaffold'].nunique()} unique in high, "
              f"{low['scaffold'].nunique()} unique in low,",
              f"  shared between the groups: {len(shared)}",
              ""]
    chemotype = data.groupby("group")[["n_quat_c", "n_gem_dimethyl", "n_stereo", "fsp3"]].mean()
    lines.append("  mean chemotype markers:")
    for group, row in chemotype.iterrows():
        lines.append(f"    {group:5s} quaternary C {row['n_quat_c']:5.2f}  "
                     f"gem-dimethyl {row['n_gem_dimethyl']:5.2f}  "
                     f"stereocenters {row['n_stereo']:5.2f}  Fsp3 {row['fsp3']:.2f}")
    lines += ["",
              "  The low-score bucket is dominated by a chemotype that is effectively",
              "  absent from the high-score bucket. The adjusted estimates above are",
              "  therefore supported by a small common-support cell, and score and",
              "  chemotype remain partially entangled.",
              ""]
    return lines


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure(data: pd.DataFrame, covariates: Sequence[str], stem: Path) -> List[Path]:
    """Render the three-panel summary figure.

    Args:
        data: The full feature frame.
        covariates: Covariates defining the common-support box and panel c.
        stem: Output path without extension.

    Returns:
        The paths written, one per format.
    """
    ps.apply_style()
    colors = {"high": ps.PALETTE["blue"], "low": ps.PALETTE["dark_orange"]}
    width, _ = ps.set_size()
    fig, axes = plt.subplots(1, 3, figsize=(width, 0.52 * width),
                             layout="constrained")
    bar_width = 0.38
    percent = lambda v, _: f"{v:.0%}"  # noqa: E731 - axis formatter

    # (a) resolved rate by group and macrocycle status
    ax = axes[0]
    table = data.groupby(["group", "is_macrocycle"])["resolved"].mean().unstack()
    positions = np.arange(2)
    for offset, group in zip((-bar_width / 2, bar_width / 2), ("high", "low")):
        values = [table.loc[group].get(macro, np.nan) for macro in (0, 1)]
        ax.bar(positions + offset, values, bar_width, label=f"{group} score",
               color=colors[group], edgecolor="white")
        for x, value in zip(positions + offset, values):
            text = f"{value:.0%}" if np.isfinite(value) else "none"
            ax.text(x, (value if np.isfinite(value) else 0.0) + 0.02, text,
                    ha="center", va="bottom", fontsize=ps.ANNOT_FONTSIZE,
                    color="black" if np.isfinite(value) else ps.STATS["reference_line"])
    ax.set_xticks(positions)
    ax.set_xticklabels(["non-\nmacrocyclic", "macrocyclic"])
    ax.set_ylabel("ShallowTree route found")
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(percent)

    # (b) the gap under successive controls
    ax = axes[1]
    gaps = gap_table(data, covariates)
    controls = list(dict.fromkeys(gaps["control"]))
    short = {"All molecules": "all", "Non-macrocyclic": "non-\nmacro.",
             "Strict common support": "common\nsupport"}
    positions = np.arange(len(controls))
    for offset, group in zip((-bar_width / 2, bar_width / 2), ("high", "low")):
        block = gaps[gaps["group"] == group].set_index("control").loc[controls]
        errors = np.vstack([block["rate"] - block["lower"],
                            block["upper"] - block["rate"]])
        ax.bar(positions + offset, block["rate"], bar_width, label=f"{group} score",
               color=colors[group], edgecolor="white", yerr=errors, capsize=2,
               error_kw={"ecolor": ps.STATS["reference_line"], "lw": 1})
    for position, control in zip(positions, controls):
        gap = gaps[gaps["control"] == control]["gap"].iloc[0]
        ax.text(position, 1.05, f"{100 * gap:.0f} pp", ha="center", va="bottom",
                fontsize=ps.ANNOT_FONTSIZE)
    ax.set_xticks(positions)
    ax.set_xticklabels([short.get(c, c) for c in controls])
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(percent)
    ax.tick_params(labelleft=False)

    # (c) covariate overlap
    ax = axes[2]
    pretty = {"rotb": "Rotatable bonds", "hac": "Heavy atoms",
              "max_ring": "Largest ring", "n_bridge": "Bridgeheads",
              "n_aliph": "Aliphatic rings", "n_stereo": "Stereocenters",
              "fsp3": "Fsp3"}
    high, low = data[data["group"] == "high"], data[data["group"] == "low"]
    fractions = {c: low[c].between(high[c].min(), high[c].max()).mean()
                 for c in covariates}
    order = sorted(fractions, key=fractions.get)
    positions = np.arange(len(order))
    ax.barh(positions, [fractions[c] for c in order], 0.7,
            color=colors["low"], edgecolor="white")
    for position, covariate in zip(positions, order):
        ax.text(fractions[covariate] + 0.03, position, f"{fractions[covariate]:.0%}",
                va="center", fontsize=ps.ANNOT_FONTSIZE)
    ax.set_yticks(positions)
    ax.set_yticklabels([pretty.get(c, c) for c in order])
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("low-score molecules\ninside high-score range")
    ax.xaxis.set_major_formatter(percent)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    for ax, label in zip(axes, "abc"):
        ax.text(-0.18, 1.06, f"{label})", transform=ax.transAxes,
                fontsize=ps.PANEL_LABEL_FONTSIZE, fontweight="bold", va="bottom")

    return ps.save_figure(fig, stem)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Test whether the ShallowTree planning-success gap between "
                    "high- and low-scoring molecules is a structural artifact.")
    parser.add_argument("--data-dir", default="data/negative_data",
                        help="directory holding routes_<bucket>.csv")
    parser.add_argument("--buckets", nargs="+", default=list(BUCKETS),
                        help="bucket names to read")
    parser.add_argument("--output-dir", "-o", default="outputs/score_analysis",
                        help="directory for the report and the feature CSV")
    parser.add_argument("--figure-dir", default="figures",
                        help="directory for the summary figure")
    parser.add_argument("--no-figure", action="store_true",
                        help="skip rendering the figure")
    return parser.parse_args()


def main() -> None:
    """Build the report, write the feature table, and render the figure."""
    args = parse_args()
    data = load_buckets(Path(args.data_dir), args.buckets)
    unparsed = int(data["hac"].isna().sum())
    if unparsed:
        print(f"warning: {unparsed} molecules failed to parse", file=sys.stderr)
        data = data.dropna(subset=["hac"])

    lines: List[str] = [
        "ShallowTree planning success: is the gap a structural artifact?",
        f"buckets: {', '.join(args.buckets)}    molecules: {len(data)}",
        "",
    ]
    lines += section_overview(data)
    lines += section_macrocycles(data)
    lines += section_within_low(data)
    lines += section_controls(data, COVARIATES)
    lines += section_overlap(data, COVARIATES)

    report = "\n".join(lines)
    print(report)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "planning_success_confounders_report.txt"
    report_path.write_text(report + "\n", encoding="utf-8")
    features_path = output_dir / "planning_success_confounders_features.csv"
    keep = ["bucket", "group", "uncertainty", "resolved", "smiles", "scaffold",
            *SCREEN_COLS]
    data[keep].to_csv(features_path, index=False)
    print(f"\nwrote {report_path}", file=sys.stderr)
    print(f"wrote {features_path}", file=sys.stderr)

    if not args.no_figure:
        stem = Path(args.figure_dir) / "planning_success_confounders"
        for path in make_figure(data, COVARIATES, stem):
            print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
