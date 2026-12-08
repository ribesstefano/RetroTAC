# Archive: pre-`retro_scores` scoring code from `stash@{0}`

These files are an **archive, not working code.** Nothing imports them, no
container installs them, and they are not expected to run. They are preserved
because they existed on no branch.

## Provenance

Recovered on 2026-12-08 from `stash@{0}` of the RetroTAC repository:

    af12af7  On llm-score: wip on llm-score before checking out collaborator
             scoring branch        (2026-07-16, base 9d20655)

That stash held 41 files. 20 of its untracked files were byte-identical to
commit `6f8dde3`, and its 5 tracked changes were superseded by the tip of the
`llm-score` branch. The 16 files here are the remainder: 15 that were
reachable from no ref at all, plus the empty
`src/protac_synth/chem_scoring/__init__.py` so the package can be imported.

## What this code is

An earlier, self-contained synthesizability-scoring implementation, written
before the package was renamed `protac_synth` -> `retrotac` and before scoring
was split out into `retro_scores/`. It is superseded in substance:

| Archived here | Became |
|---|---|
| `src/protac_synth/chem_scoring/rascore.py` (143 lines, `RAScorer`) | `retro_scores/mol_scores/ra_score.py` (23-line wrapper) |
| `src/protac_synth/chem_scoring/scscore.py` (158 lines, `SCScorer`) | `retro_scores/mol_scores/sc_score.py` (33-line wrapper) |
| `src/protac_synth/chem_scoring/{scorer,rule_based,config}.py` | `retro_scores/mol_scores/scoring.py` + `_utils.py` |
| `scripts/chem_route_scoring/route_scores.py` (225 lines) | `retro_scores/route_scores/route_tree_score.py` (577 lines) |
| `config/scoring_config.toml` | deleted; configuration moved into `retro_scores/` |
| `setup_env.sh` | deleted project-wide; replaced by the Apptainer images |

`scripts/analysis/aggregate_route_scores.py`, `scripts/data_preprocessing/tpddb_split.py`
and `setup_env.sh` are near-duplicates of versions that *did* reach `main`'s
history (6, 40 and 17 differing lines against commit `e566821`).

## Why it is not on `main`

It predates the `retro_scores/` split and the `protac_synth` -> `retrotac`
rename, imports a `src/` layout the repo no longer has, and depends on
`setup_env.sh`, which is gone. Restoring any of it would mean porting it
forward, not merging it.

Read it for reference. Do not import from it.
