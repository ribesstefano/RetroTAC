"""Draw route steps with three or more reactants: product, arrow, reactants.

One figure per step. The left side (the product of the retrosynthetic step) is
drawn at the left, then an arrow, then every dot-separated reactant of the right
side, joined by ``+``. The steps come from the same scan as
``list_multi_reactant_steps.py`` (reactant side with more than one ``.``), so
the figures are drawn from exactly the lines of that file.

Rendering
---------
Every molecule is drawn by RDKit at the **same bond length** (``--bond-length``
pixels) on its own auto-sized transparent canvas, so a small reagent such as
``O`` stays small beside a 40-heavy-atom intermediate instead of being blown up
to fill a panel. Panel widths in the figure are proportional to the image
widths, and every panel is bottom-aligned on a common baseline height. Each
molecule is captioned with its heavy-atom count, the quantity the balance term
``B`` is built from. Counting uses RDKit's own count on the parsed molecule; a
reactant that RDKit cannot parse is shown as its SMILES text, not dropped.

Which steps
-----------
``--n`` distinct reaction strings are drawn, chosen by a seeded random sample
(``--seed``) so the selection is reproducible. A reaction that repeats across
routes is drawn once, labelled with its first row and depth. ``--min-reactants``
sets the cut (default 3, i.e. more than one dot). ``--four-plus`` forces at least
that many of the ``--n`` figures to have 4 or more reactants (default 3); those
are rare (84 of 1,186 steps), so a plain random sample would usually show none.

Usage (from the repo root; needs pandas, matplotlib and RDKit)::

    .venv/bin/python scripts/dataset/plot_multi_reactant_steps.py
    .venv/bin/python scripts/dataset/plot_multi_reactant_steps.py \\
        --n 12 --seed 0 --output-dir outputs/route_score_analysis/multi_reactant_figs
"""
from __future__ import annotations

import argparse
import io
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402

from list_multi_reactant_steps import (  # noqa: E402
    DEFAULT_INPUT,
    REPO_ROOT,
    find_multi_reactant_steps,
    split_reactants,
)
from pubstyle import apply_style, save_figure  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "route_score_analysis" / "multi_reactant_figs"
MIN_PANEL_PX = 150.0  # narrowest molecule panel, in RDKit canvas pixels
PIXELS_PER_INCH = 100.0  # converts the RDKit canvas width to inches at --scale 1


def render_molecule(smiles: str, bond_length: int) -> Tuple[Optional[np.ndarray], Optional[int]]:
    """Draw one SMILES on an auto-sized transparent canvas at a fixed bond length.

    Args:
        smiles: The molecule.
        bond_length: Drawn bond length in pixels, shared by every molecule.

    Returns:
        ``(rgba_image, heavy_atoms)``; ``(None, None)`` when RDKit cannot parse
        the SMILES.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    drawer = rdMolDraw2D.MolDraw2DCairo(-1, -1)  # flexicanvas: sized to the drawing
    options = drawer.drawOptions()
    options.fixedBondLength = bond_length
    options.clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    image = mpimg.imread(io.BytesIO(drawer.GetDrawingText()), format="png")
    return image, mol.GetNumHeavyAtoms()


def draw_step(
    reaction: str, row: int, depth: str, bond_length: int, scale: float
) -> plt.Figure:
    """Build the figure for one step: product, arrow, reactant + reactant + ...

    Args:
        reaction: ``product => R1.R2.R3`` string.
        row: 1-based CSV row the step first appears in, for the caption; the
            same numbering ``list_multi_reactant_steps.py`` writes.
        depth: Route-dict depth key the step sits under, for the caption.
        bond_length: Drawn bond length in pixels.
        scale: Multiplier on the figure size, to enlarge or shrink every panel.

    Returns:
        The matplotlib figure.
    """
    product = reaction.split("=>", 1)[0].strip()
    reactants = split_reactants(reaction) or []
    molecules = [product] + reactants

    rendered = [render_molecule(smiles, bond_length) for smiles in molecules]
    # Fallback size for an unparsable SMILES, so its text still gets a panel.
    sizes = [(img.shape[1], img.shape[0]) if img is not None else (120, 60) for img, _ in rendered]
    # Panels are at least MIN_PANEL_PX wide so the caption of a tiny reagent
    # (``O``, ``N``) fits and does not run into the neighbouring ``+``.
    panel_w = [max(float(w), MIN_PANEL_PX) for w, _h in sizes]

    # Column layout: product | arrow | r1 | + | r2 | + | r3 ...
    arrow_w, plus_w = 70.0, 36.0
    widths: List[float] = [panel_w[0], arrow_w]
    kinds: List[str] = ["mol", "arrow"]
    for index in range(1, len(molecules)):
        if index > 1:
            widths.append(plus_w)
            kinds.append("plus")
        widths.append(panel_w[index])
        kinds.append("mol")
    caption_px = 40.0  # strip under the molecules holding the heavy-atom caption
    height_px = max(h for _w, h in sizes) + caption_px

    fig_w = sum(widths) / PIXELS_PER_INCH * scale
    fig_h = height_px / PIXELS_PER_INCH * scale + 0.35  # + title strip
    fig = plt.figure(figsize=(fig_w, fig_h))
    grid = fig.add_gridspec(1, len(widths), width_ratios=widths, wspace=0.0,
                            left=0.0, right=1.0, bottom=0.0, top=1 - 0.35 / fig_h)

    mol_index = 0
    for column, kind in enumerate(kinds):
        ax = fig.add_subplot(grid[0, column])
        ax.axis("off")
        if kind == "arrow":
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.annotate("", xy=(0.92, 0.5), xytext=(0.08, 0.5),
                        arrowprops=dict(arrowstyle="-|>", lw=1.6, color="black"))
        elif kind == "plus":
            ax.text(0.5, 0.5, "+", ha="center", va="center", fontsize=16, transform=ax.transAxes)
        else:
            image, heavy = rendered[mol_index]
            panel_width = widths[column]
            # Pixel coordinates (y down): molecule centred above the caption strip,
            # every caption on the same baseline.
            ax.set_xlim(0, panel_width)
            ax.set_ylim(height_px, 0)
            if image is not None:
                img_h, img_w = image.shape[0], image.shape[1]
                x0 = (panel_width - img_w) / 2
                y0 = (height_px - caption_px - img_h) / 2
                ax.imshow(image, extent=(x0, x0 + img_w, y0 + img_h, y0),
                          aspect="auto", interpolation="lanczos")
                caption = f"{heavy} heavy atoms"
            else:
                ax.text(panel_width / 2, (height_px - caption_px) / 2, molecules[mol_index],
                        ha="center", va="center", fontsize=7, wrap=True)
                caption = "unparsable SMILES"
            ax.text(panel_width / 2, height_px - caption_px / 2, caption,
                    ha="center", va="center", fontsize=7, color="0.35")
            mol_index += 1

    fig.suptitle(
        f"row {row}, depth {depth}: 1 product -> {len(reactants)} reactants",
        x=0.01, y=1 - 0.05 / fig_h, ha="left", va="top", fontsize=8, color="0.25",
    )
    return fig


def choose_steps(
    hits: List[Tuple[int, str, int, str]], n: int, seed: int, four_plus: int
) -> List[Tuple[int, str, int, str]]:
    """Pick ``n`` distinct reactions, reproducibly, with a quota of 4+ reactant steps.

    Args:
        hits: Output of :func:`find_multi_reactant_steps`.
        n: Number of figures.
        seed: Seed of the sampler.
        four_plus: Minimum number of picks with four or more reactants (capped
            by how many distinct such reactions exist).

    Returns:
        ``n`` hits (fewer if there are fewer distinct reactions), in row order.
    """
    first_seen: Dict[str, Tuple[int, str, int, str]] = {}
    for hit in hits:  # keep the first occurrence of each reaction string
        first_seen.setdefault(hit[3], hit)
    distinct = list(first_seen.values())
    rng = random.Random(seed)
    many = [hit for hit in distinct if hit[2] >= 4]
    picked = rng.sample(many, min(four_plus, len(many), n))
    chosen_ids = {hit[3] for hit in picked}
    pool = [hit for hit in distinct if hit[3] not in chosen_ids]
    picked += rng.sample(pool, min(n - len(picked), len(pool)))
    return sorted(picked, key=lambda hit: hit[0])


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="routes CSV with a `route` column")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n", type=int, default=12, help="number of figures (default 12)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default 0)")
    parser.add_argument("--min-reactants", type=int, default=3, help="default 3: more than one dot")
    parser.add_argument("--four-plus", type=int, default=3,
                        help="minimum number of figures with 4+ reactants (default 3)")
    parser.add_argument("--bond-length", type=int, default=40, help="drawn bond length in px (default 40)")
    parser.add_argument("--scale", type=float, default=1.0, help="figure size multiplier (default 1)")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], help="output formats")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Scan the CSV, sample steps, draw one figure each and list what was written."""
    args = parse_args(argv)
    apply_style()
    frame = pd.read_csv(args.input, usecols=["route"])
    hits, _steps, _routes = find_multi_reactant_steps(frame["route"], args.min_reactants)
    chosen = choose_steps(hits, args.n, args.seed, args.four_plus)
    print(f"{len(hits)} matching steps; drawing {len(chosen)} distinct reactions (seed {args.seed})")
    for row, depth, n_reactants, reaction in chosen:
        # +1: hits carry the 0-based positional row; every label the two scripts
        # write is 1-based, so the figures and the CSV name the same molecule.
        label_row = row + 1
        fig = draw_step(reaction, label_row, depth, args.bond_length, args.scale)
        stem = args.output_dir / f"step_row{label_row:05d}_d{depth}_{n_reactants}r"
        paths = save_figure(fig, stem, args.formats)
        print(f"  row {label_row} depth {depth} ({n_reactants} reactants): {paths[0]}")


if __name__ == "__main__":
    main()
