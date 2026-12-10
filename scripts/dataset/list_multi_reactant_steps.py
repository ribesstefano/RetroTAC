"""List the reaction steps of a routes CSV that have more than two reactants.

A step is written ``product => R1.R2.R3`` in the ``route`` column. This script
keeps every step whose reactant side holds **more than one ``.``** (three or more
dot-separated components) and writes them twice into ``--output-dir``: as a text
report to read, and as a CSV to load.

Definitions
-----------
* Reactants are split on ``.`` exactly as :func:`route_tree_score.parse_route`
  does (tokens stripped, empty tokens dropped), so the count here is the count
  the balance term ``B`` sees. A dot is a dot: SMILES also uses it for the
  components of a salt or a mixture, so a "3-reactant" step can be a two-reactant
  coupling with a counter-ion or solvent attached. Every reactant is printed
  verbatim on the line, so a salt shows up as a lone ``Cl`` / ``[Na+]`` token.
* The product side is never counted; only the reactant side of ``=>``.
* One line per step *occurrence*. A reaction that repeats in several routes (or
  twice in one route) is listed each time, with its row and depth, so the file
  reconciles with a row-level analysis. The summary header also reports the
  number of distinct reaction strings.

Output format
-------------
Both files carry the same rows in the same order, and differ only in what they
are for: ``multi_reactant_steps.txt`` is the readable report, with ``#`` summary
lines on top and one tab-separated step per line; ``multi_reactant_steps.csv`` is
the same table for pandas, with a header row and the whole ``route`` cell added.

===============  =========================================================
column           meaning
===============  =========================================================
``row``          1-based row of the input CSV, header excluded, so row 1 is
                 the first molecule. Add 1 again for the line number in the
                 file.
``depth``        key of the route dict the step sits under.
``n_reactants``  number of dot-separated reactants.
``reaction``     verbatim ``product => reactants`` string.
``route``        the input's whole ``route`` cell (CSV only), so a step can
                 be put back in context without reopening the input.
===============  =========================================================

Usage (from the repo root; needs pandas only)::

    .venv/bin/python scripts/dataset/list_multi_reactant_steps.py
    .venv/bin/python scripts/dataset/list_multi_reactant_steps.py \\
        --input data/routes/routes.csv \\
        --output-dir outputs/route_score_analysis
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "data" / "routes" / "routes.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "route_score_analysis"
REPORT_NAME = "multi_reactant_steps.txt"
TABLE_NAME = "multi_reactant_steps.csv"


def parse_route_cell(raw: Any) -> Dict[Any, Sequence[Any]]:
    """Read one route cell: a dict already, its string repr, or a blank/NaN cell.

    Same behaviour as :func:`route_tree_score.parse_route_cell`; repeated here so
    this script needs neither RDKit nor the scorer's import machinery.

    Args:
        raw: The cell value.

    Returns:
        The ``{depth: [[reaction, label], ...]}`` dict, empty if unreadable.
    """
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def split_reactants(reaction: str) -> Optional[List[str]]:
    """Return the reactant tokens of ``product => R1.R2...``, or None if malformed.

    Splitting matches :func:`route_tree_score.parse_route`: on ``.``, tokens
    stripped, empty tokens dropped; a step with no ``=>``, or an empty product or
    reactant side, is skipped by the scorer and therefore here.

    Args:
        reaction: A reaction string.

    Returns:
        The reactant SMILES, or None when the scorer would skip the step.
    """
    if "=>" not in reaction:
        return None
    product_part, reactant_part = reaction.split("=>", 1)
    reactants = [token.strip() for token in reactant_part.split(".") if token.strip()]
    if not product_part.strip() or not reactants:
        return None
    return reactants


def find_multi_reactant_steps(
    routes: pd.Series, min_reactants: int = 3
) -> Tuple[List[Tuple[int, str, int, str]], int, int]:
    """Collect every step with at least ``min_reactants`` reactants.

    Args:
        routes: The ``route`` column.
        min_reactants: Smallest reactant count to keep (3 == "more than one dot").

    Returns:
        ``(hits, n_steps, n_routes_with_hit)``: ``hits`` holds
        ``(row, depth, n_reactants, reaction)`` tuples in input order, ``n_steps``
        is the number of parsable steps overall, ``n_routes_with_hit`` the number
        of rows contributing at least one hit. ``row`` is **0-based** here, the
        positional index into ``routes``; :func:`render` and :func:`build_table`
        shift it to 1-based on the way out, so callers indexing back into the
        frame use it as it stands.
    """
    hits: List[Tuple[int, str, int, str]] = []
    n_steps = 0
    rows_with_hit = set()
    for row, raw in enumerate(routes):
        for depth, entries in parse_route_cell(raw).items():
            for entry in entries:
                reaction = str(entry[0] if isinstance(entry, (list, tuple)) else entry)
                reactants = split_reactants(reaction)
                if reactants is None:
                    continue
                n_steps += 1
                if len(reactants) >= min_reactants:
                    hits.append((row, str(depth), len(reactants), reaction.strip()))
                    rows_with_hit.add(row)
    return hits, n_steps, len(rows_with_hit)


def render(
    hits: List[Tuple[int, str, int, str]],
    n_rows: int,
    n_steps: int,
    n_routes_with_hit: int,
    input_path: Path,
) -> str:
    """Format the text report: ``#`` summary header, then one tab-separated line per hit.

    Args:
        hits: Output of :func:`find_multi_reactant_steps`.
        n_rows: Number of rows in the input.
        n_steps: Number of parsable steps overall.
        n_routes_with_hit: Rows with at least one hit.
        input_path: The input CSV, recorded in the header.

    Returns:
        The file contents.
    """
    by_count = Counter(n for _row, _depth, n, _reaction in hits)
    distinct = len({reaction for _row, _depth, _n, reaction in hits})
    lines = [
        "# Reaction steps with more than two reactants (reactant side has > 1 '.')",
        f"# input: {input_path}",
        f"# rows: {n_rows}; parsable steps: {n_steps}",
        f"# matching steps (occurrences): {len(hits)}; distinct reaction strings: {distinct}",
        f"# rows with at least one matching step: {n_routes_with_hit}",
        "# by reactant count: "
        + ", ".join(f"{n} reactants: {by_count[n]}" for n in sorted(by_count)),
        f"# full table with the `route` column: {TABLE_NAME}",
        "# columns: row (1-based)\tdepth\tn_reactants\treaction",
    ]
    lines.extend(f"{row + 1}\t{depth}\t{n}\t{reaction}" for row, depth, n, reaction in hits)
    return "\n".join(lines) + "\n"


def build_table(hits: List[Tuple[int, str, int, str]], routes: pd.Series) -> pd.DataFrame:
    """Build the CSV table: one row per matching step, with its whole route cell.

    Args:
        hits: Output of :func:`find_multi_reactant_steps`, with 0-based rows.
        routes: The ``route`` column the hits were found in, indexed positionally.

    Returns:
        A frame with ``row`` (1-based), ``depth``, ``n_reactants``, ``reaction``
        and ``route``, in the order the steps appear in the input.
    """
    return pd.DataFrame(
        {
            "row": [row + 1 for row, _depth, _n, _reaction in hits],
            "depth": [depth for _row, depth, _n, _reaction in hits],
            "n_reactants": [n for _row, _depth, n, _reaction in hits],
            "reaction": [reaction for _row, _depth, _n, reaction in hits],
            # iloc, not loc: `row` is the positional index enumerate produced.
            "route": [routes.iloc[row] for row, _depth, _n, _reaction in hits],
        }
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="routes CSV with a `route` column")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory to write `{REPORT_NAME}` and `{TABLE_NAME}` into",
    )
    parser.add_argument(
        "--min-reactants",
        type=int,
        default=3,
        help="smallest reactant count to list (default 3, i.e. more than one dot)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Read the CSV, collect the steps, write the report and table, print the summary."""
    args = parse_args(argv)
    frame = pd.read_csv(args.input, usecols=["route"])
    hits, n_steps, n_routes = find_multi_reactant_steps(frame["route"], args.min_reactants)
    text = render(hits, len(frame), n_steps, n_routes, args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / REPORT_NAME
    table_path = args.output_dir / TABLE_NAME
    report_path.write_text(text)
    build_table(hits, frame["route"]).to_csv(table_path, index=False)
    print("".join(line + "\n" for line in text.splitlines() if line.startswith("#")), end="")
    print(f"wrote {report_path}")
    print(f"wrote {table_path}")


if __name__ == "__main__":
    main()
