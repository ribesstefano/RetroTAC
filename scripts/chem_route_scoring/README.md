# Scoring retrosynthesis routes

Scores whole routes from [`data/routes/routes.csv`](../../data/routes/routes.csv)
(or a similarly-shaped CSV): structural route metrics, the existing
HAC-weighted stock-availability score, and every molecule-level score from
[`scripts/chem_mol_scoring/`](../chem_mol_scoring/) rolled up
(mean/median/min/max/std) across the molecules that make up each route.

```bash
python scripts/chem_route_scoring/route_scores.py \
    data/routes/routes.csv \
    data/processed/chem_route_scoring/routes_scored.csv
```

`data/routes/routes.csv` is the default input, so this also works:

```bash
python scripts/chem_route_scoring/route_scores.py data/processed/chem_route_scoring/routes_scored.csv
```

Reuses [`protac_synth.route_parsing`](../../src/protac_synth/route_parsing.py)
(the same route-cell parser used by [`scripts/llm_scoring/`](../llm_scoring/)),
so a "route" here means exactly what it means there:
`{depth: [[reaction_smiles, metadata], ...], ...}`, where `=>` is
`product => precursors`.

## Output columns

| Group | Columns | Source |
|-------|---------|--------|
| Structural | `route_resolved`, `route_resolved_depth`, `route_in_stock`, `route_n_steps`, `route_max_depth`, `route_n_building_blocks`, `route_n_unresolved_leaves`, `route_convergence` | read straight off the parsed route graph |
| Stock availability | `route_hac_weighted_score` | reuses `protac_synth.retro_scores.hac_score.compute_hac_weighted_score` |
| Molecule-score rollup | `<group>_<score>_<method>`, e.g. `all_sa_score_mean`, `all_scscore_max` | `scripts/chem_mol_scoring` scorers, aggregated per `[route.aggregation]` in the TOML config |

`route_hac_weighted_score` and `route_convergence` are `null` (not `0`) for
rows with no route at all (`resolved == False`) -- there is nothing to
weight, which is different from a route that resolved but has nothing in
stock. The molecule-score rollup still covers these rows via the route's
target molecule, so `all_sa_score_mean` etc. stay populated even when no
route was found.

By default `[route.aggregation].groups = ["all"]` pools every unique molecule
in a route (target + intermediates + building blocks + unresolved leaves).
Add `"target"`, `"intermediate"`, `"building_block"`, and/or `"unresolved"`
in [`config/scoring_config.toml`](../../config/scoring_config.toml) for a
per-role breakdown -- each added group multiplies the rollup column count
(groups x scores x aggregation methods), so add only what you need.

## Options

```bash
python scripts/chem_route_scoring/route_scores.py \
    <in_csv> <out_csv> \
    --config config/scoring_config.toml \
    --molecule-output data/processed/chem_route_scoring/routes_molecule_scores.csv \
    --limit 200   # dry run over the first N routes
```

`--molecule-output` dumps the deduplicated per-molecule score lookup used
for the rollup (one row per unique molecule across the whole input, scored
once even if it recurs across many routes) -- useful for auditing which
building blocks are driving a route's aggregate score.
