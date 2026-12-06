"""stratum_summary.py

Per-stratum, per-budget summary of ShallowTree label variation across repeated
searches.

For each molecule and each time budget, take its N replicate route scores and
compute the within-molecule mean, SD (ddof=1) and max. Then average each of
those over the molecules of a stratum. Budgets are kept separate (not pooled).

Input: the wide label table ``sensitivity_labels.csv`` with one column per run,
named ``b<budget_s>_r<replicate>`` (e.g. ``b600_r0``), plus ``candidate_id`` and
``stratum``.

Outputs (in ``--output-dir``):
    sensitivity_stratum_summary.csv   one row per stratum (+ ALL), columns
                                      ``<budget>_{mean,sd,max}``
    sensitivity_stratum_summary.md    the same table in Markdown, plus the
                                      solvability table
    sensitivity_solvability_by_stratum.csv
                                      per stratum and budget: molecules with
                                      all / no / at least one replicate solved

Example
-------
    python scripts/shallowtree_sensitivity/stratum_summary.py \\
        --input outputs/shallowtree_sensitivity/sensitivity_labels.csv \\
        --output-dir outputs/shallowtree_sensitivity

Needs only pandas, e.g. ``apptainer/inference.sif``.
"""

from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path

import pandas as pd

RUN_RE = re.compile(r"^b(\d+)_r(\d+)$")
STRATUM_ORDER = ["macrocycle", "low", "medium", "high"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    p.add_argument("--input", type=Path,
                   default=Path("outputs/shallowtree_sensitivity/sensitivity_labels.csv"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("outputs/shallowtree_sensitivity"))
    p.add_argument("--decimals", type=int, default=4)
    p.add_argument("--search-results", type=Path,
                   default=Path('outputs/shallowtree_sensitivity/sensitivity.csv'))
    return p.parse_args()


def budget_label(seconds: int) -> str:
    return f"{seconds // 60}min" if seconds % 60 == 0 else f"{seconds}s"


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    if df.empty or df['candidate_id'].duplicated().any():
        raise ValueError('Expected one nonempty row per unique candidate_id')
    runs: dict[int, list[str]] = {}
    for col in df.columns:
        m = RUN_RE.match(col)
        if m:
            runs.setdefault(int(m.group(1)), []).append(col)
    if not runs:
        raise SystemExit(f"no b<budget>_r<rep> columns in {args.input}")

    per_mol = df[["candidate_id", "stratum"]].copy()
    budgets = sorted(runs, reverse=True)  # longest budget first
    for b in budgets:
        vals = df[sorted(runs[b])]
        if len(runs[b]) != 3 or vals.isna().any().any():
            raise ValueError(f'Expected three nonmissing scores per molecule at budget {b}')
        tag = budget_label(b)
        per_mol[f"{tag}_mean"] = vals.mean(axis=1)
        per_mol[f"{tag}_sd"] = vals.std(axis=1, ddof=1)
        per_mol[f"{tag}_max"] = vals.max(axis=1)

    stat_cols = [c for c in per_mol.columns if c not in ("candidate_id", "stratum")]
    summary = per_mol.groupby("stratum")[stat_cols].mean()
    order = [s for s in STRATUM_ORDER if s in summary.index] + \
            [s for s in summary.index if s not in STRATUM_ORDER]
    summary = summary.loc[order]
    summary.loc["ALL"] = per_mol[stat_cols].mean()
    summary.insert(0, "n", list(per_mol.groupby("stratum").size().loc[order]) + [len(per_mol)])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_mol.to_csv(args.output_dir / 'sensitivity_per_molecule_by_budget.csv', index=False)

    # Rank only within a budget; average ranks handle ties without arbitrary ordering.
    pairs = []
    for b in budgets:
        for a, c in combinations(sorted(runs[b]), 2):
            ra = df[a].rank(ascending=False)
            rc = df[c].rank(ascending=False)
            pairs.append(dict(budget=budget_label(b), run_a=a, run_b=c,
                              spearman=ra.corr(rc),
                              mean_abs_rank_shift=(ra-rc).abs().mean(),
                              max_abs_rank_shift=(ra-rc).abs().max()))
    pair_df = pd.DataFrame(pairs)
    pair_df.to_csv(args.output_dir / 'sensitivity_ranking_by_budget.csv', index=False)
    print('Within-budget ranking agreement across all sampled molecules:')
    print(pair_df.groupby('budget')[['spearman', 'mean_abs_rank_shift',
                                     'max_abs_rank_shift']].agg(['mean', 'min', 'max']))
    raw = pd.read_csv(args.search_results).set_index('candidate_id')
    if raw.index.duplicated().any() or set(raw.index) != set(df.candidate_id):
        raise ValueError('Search results and labels must contain the same unique candidates')
    raw = raw.loc[df.candidate_id].reset_index()
    if raw.stratum.tolist() != df.stratum.tolist():
        raise ValueError('Strata differ between search results and labels')
    diagnostics = []
    for b in budgets:
        cols = sorted(runs[b])
        resolved = raw[[c + '_resolved' for c in cols]].astype(str).apply(
            lambda x: x.str.lower().eq('true')).all(axis=1)
        for panel, mask in [('all', pd.Series(True, index=df.index)),
                            ('complete_in_all_replicates', resolved)]:
            vals = df.loc[mask, cols]
            diagnostics.append(dict(
                budget=budget_label(b), panel=panel, n=len(vals),
                mean_within_sd=vals.std(axis=1, ddof=1).mean(),
                mean_within_range=(vals.max(axis=1)-vals.min(axis=1)).mean(),
                max_within_range=(vals.max(axis=1)-vals.min(axis=1)).max()))
    diagnostic_df = pd.DataFrame(diagnostics)
    diagnostic_df.to_csv(args.output_dir / 'sensitivity_complete_route_check.csv', index=False)
    print(diagnostic_df.to_string(index=False))
    summary.round(args.decimals).to_csv(args.output_dir / "sensitivity_stratum_summary.csv",
                                        index_label="stratum")

    # Markdown: mean ± SD and max, per budget
    reps = {budget_label(b): len(runs[b]) for b in budgets}
    d = args.decimals
    header = ["stratum", "n"]
    for tag in reps:
        header += [f"{tag} mean ± SD", f"{tag} max"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for s, row in summary.iterrows():
        cells = [str(s), str(int(row["n"]))]
        for tag in reps:
            cells += [f"{row[f'{tag}_mean']:.{d}f} ± {row[f'{tag}_sd']:.{d}f}",
                      f"{row[f'{tag}_max']:.{d}f}"]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"

    # Solvability per stratum and budget: all / none / at least one replicate
    # found a complete route (``<run>_resolved`` in the raw search results).
    solved = {}
    for b in budgets:
        cols = [c + "_resolved" for c in sorted(runs[b])]
        flags = raw[cols].astype(str).apply(lambda x: x.str.lower().eq("true"))
        solved[budget_label(b)] = flags
    kinds = [("all solved", lambda f: f.all(axis=1)),
             ("all unsolved", lambda f: ~f.any(axis=1)),
             ("≥1 solved", lambda f: f.any(axis=1))]
    groups = [(s, raw.stratum.eq(s)) for s in order] + \
             [("ALL", pd.Series(True, index=raw.index))]
    sol_rows, sol_lines = [], []
    sol_header = ["stratum", "n"] + [f"{k} ({tag})" for k, _ in kinds for tag in solved]
    sol_lines += ["| " + " | ".join(sol_header) + " |", "|" + "---|" * len(sol_header)]
    for s, mask in groups:
        n = int(mask.sum())
        row, cells = {"stratum": s, "n": n}, [s, str(n)]
        for k, fn in kinds:
            for tag, flags in solved.items():
                cnt = int(fn(flags[mask]).sum())
                row[f"{k} {tag} n"], row[f"{k} {tag} pct"] = cnt, 100 * cnt / n
                cells.append(f"{cnt} ({100 * cnt / n:.0f}%)")
        sol_rows.append(row)
        sol_lines.append("| " + " | ".join(cells) + " |")
    pd.DataFrame(sol_rows).round(args.decimals).to_csv(
        args.output_dir / "sensitivity_solvability_by_stratum.csv", index=False)
    md += "\nSolvability across replicate runs, per budget\n\n" + "\n".join(sol_lines) + "\n"

    # Within-stratum rank agreement, per budget: run vs run, run vs the
    # per-molecule mean and max, and RetroTAC prediction vs mean / max.
    # Spearman = Pearson on average ranks; NaN if a column is constant.
    def rho(x: pd.Series, y: pd.Series) -> float:
        return x.corr(y, method="spearman")

    rank_rows = []
    for b in budgets:
        tag, cols = budget_label(b), sorted(runs[b])
        for s, mask in groups:
            v = df.loc[mask, cols]
            mean_s, max_s = v.mean(axis=1), v.max(axis=1)
            rr = pd.Series([rho(v[a], v[c]) for a, c in combinations(cols, 2)])
            rm = pd.Series([rho(v[a], mean_s) for a in cols])
            rx = pd.Series([rho(v[a], max_s) for a in cols])
            pred = raw.loc[mask, "prediction"]
            rank_rows.append(dict(
                budget=tag, stratum=s, n=int(mask.sum()),
                run_vs_run_mean=rr.mean(), run_vs_run_sd=rr.std(ddof=1),
                run_vs_mean_mean=rm.mean(), run_vs_mean_sd=rm.std(ddof=1),
                run_vs_max_mean=rx.mean(), run_vs_max_sd=rx.std(ddof=1),
                retrotac_vs_mean=rho(pred, mean_s), retrotac_vs_max=rho(pred, max_s)))
    rank_df = pd.DataFrame(rank_rows)
    rank_df.round(args.decimals).to_csv(
        args.output_dir / "sensitivity_rank_agreement_by_stratum.csv", index=False)
    for tag in solved:
        sub = rank_df[rank_df.budget == tag]
        hdr = ["stratum", "n", "run vs run ρ", "run vs mean ρ", "run vs max ρ",
               "RetroTAC vs mean ρ", "RetroTAC vs max ρ"]
        md += (f"\nWithin-stratum Spearman, {tag} (mean ± SD over run pairs / runs)\n\n"
               "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for _, r in sub.iterrows():
            md += "| " + " | ".join([
                r.stratum, str(r.n),
                f"{r.run_vs_run_mean:.3f} ± {r.run_vs_run_sd:.3f}",
                f"{r.run_vs_mean_mean:.3f} ± {r.run_vs_mean_sd:.3f}",
                f"{r.run_vs_max_mean:.3f} ± {r.run_vs_max_sd:.3f}",
                f"{r.retrotac_vs_mean:.3f}", f"{r.retrotac_vs_max:.3f}"]) + " |\n"

    # Agreement with RetroTAC, per stratum and budget. Spearman over the
    # molecules of a stratum (average ranks for ties, e.g. unsolved = 0):
    #   per-run : rho(prediction, run r) for each replicate r -> mean, SD (ddof=1)
    #   run-run : rho(run a, run b) over replicate pairs      -> mean, SD (ddof=1)
    #   mean/max: rho(prediction, per-molecule mean / max over replicates)
    pred = raw["prediction"]
    rho_rows = []
    for b in budgets:
        tag, cols = budget_label(b), sorted(runs[b])
        for s, mask in groups:
            v, p = df.loc[mask, cols], pred[mask]
            per_run = pd.Series([p.corr(v[c], method="spearman") for c in cols])
            run_run = pd.Series([v[a].corr(v[c], method="spearman")
                                 for a, c in combinations(cols, 2)])
            rho_rows.append(dict(
                budget=tag, stratum=s, n=int(mask.sum()),
                rho_pred_run_mean=per_run.mean(), rho_pred_run_sd=per_run.std(ddof=1),
                rho_run_run_mean=run_run.mean(), rho_run_run_sd=run_run.std(ddof=1),
                rho_pred_meanlabel=p.corr(v.mean(axis=1), method="spearman"),
                rho_pred_maxlabel=p.corr(v.max(axis=1), method="spearman")))
    rho_df = pd.DataFrame(rho_rows)
    rho_df.round(args.decimals).to_csv(
        args.output_dir / "sensitivity_spearman_by_stratum.csv", index=False)
    for tag in solved:
        sub = rho_df[rho_df.budget == tag]
        md += (f"\nSpearman rho per stratum, {tag} budget\n\n"
               "| stratum | n | pred vs single run, mean ± SD | run vs run, mean ± SD "
               "| pred vs mean label | pred vs max label |\n|---|---|---|---|---|---|\n")
        for _, r in sub.iterrows():
            md += (f"| {r.stratum} | {r.n} | {r.rho_pred_run_mean:.3f} ± {r.rho_pred_run_sd:.3f} "
                   f"| {r.rho_run_run_mean:.3f} ± {r.rho_run_run_sd:.3f} "
                   f"| {r.rho_pred_meanlabel:.3f} | {r.rho_pred_maxlabel:.3f} |\n")

    (args.output_dir / "sensitivity_stratum_summary.md").write_text(md)
    print(f"replicates per budget: {reps}")
    print(md)


if __name__ == "__main__":
    main()
