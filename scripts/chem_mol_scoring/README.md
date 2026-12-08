# Scoring individual molecules

Standard cheminformatics synthesizability/complexity scores for any SMILES
column: SA score, NP score, QED, a bundle of RDKit complexity descriptors
(rule-based), and SCScore + RAscore (AI-based). Every scorer is independently
toggleable in [`config/scoring_config.toml`](../../config/scoring_config.toml).

```bash
python scripts/chem_mol_scoring/molecule_scores.py \
    data/routes/routes.csv \
    data/processed/chem_mol_scoring/routes_molecule_scores.csv
```

## Scores

| Score | TOML section | Kind | Range | Direction |
|-------|--------------|------|-------|-----------|
| `sa_score` | `[rule_based.sa_score]` | fragment contribution (Ertl & Schuffenhauer, 2009) | ~[1, 10] | LOW = easier |
| `np_score` | `[rule_based.np_score]` | fragment contribution (Ertl et al., 2008) | ~[-5, 5] | HIGH = more natural-product-like |
| `qed` | `[rule_based.qed]` | RDKit `QED.qed` (Bickerton et al., 2012) | [0, 1] | HIGH = more drug-like |
| `desc_*` | `[rule_based.descriptors]` | plain RDKit descriptors (MolWt, TPSA, BertzCT, ...) | varies | see RDKit docs |
| `scscore` | `[ai_based.scscore]` | learned MLP (Coley et al., 2018) | (1, 5) | HIGH = more synthetically complex |
| `rascore` | `[ai_based.rascore]` | learned XGBoost classifier (Thakkar et al., 2021) | [0, 1] | HIGH = more retrosynthetically accessible |

`sa_score` and `np_score` are lazily imported from RDKit's own bundled
`Contrib/` scripts (shipped inside the `rdkit` PyPI wheel already pinned in
`pyproject.toml` -- no extra download). `scscore` and `rascore` need
pretrained weights fetched/converted once, into the paths set by
`weights_path`/`model_path` in the TOML (`data/external/` is gitignored,
matching the project's convention for large external files):

```bash
# SCScore (Coley et al., 2018) -- https://github.com/connorcoley/scscore
mkdir -p data/external/scscore/full_reaxys_model_1024bool
curl -L -o data/external/scscore/full_reaxys_model_1024bool/model.ckpt-10654.as_numpy.json.gz \
    https://raw.githubusercontent.com/connorcoley/scscore/master/models/full_reaxys_model_1024bool/model.ckpt-10654.as_numpy.json.gz

# RAscore (Thakkar et al., 2021) -- https://github.com/reymond-group/RAscore
# Not a plain download: the pretrained model predates this project's pinned
# xgboost and no longer unpickles directly (see the script's docstring for
# why), so this fetches AND converts it to XGBoost's native format in one step.
python scripts/chem_mol_scoring/convert_rascore_model.py
```

If the weights/model are missing, `scscore`/`rascore` are simply null in the
output (one warning logged, not a crash) -- see
`protac_synth.chem_scoring.{scscore,rascore}`.

## Options

```bash
python scripts/chem_mol_scoring/molecule_scores.py \
    <in_csv> <out_csv> \
    --smiles-column SMILES \
    --config config/scoring_config.toml \
    --limit 200   # dry run over the first N rows
```

Each unique SMILES is scored once; unparseable SMILES get null scores rather
than dropping the row. For scoring the molecules *inside* a retrosynthesis
route and rolling those scores up to one row per route, see
[`scripts/chem_route_scoring/`](../chem_route_scoring/) instead -- it calls
the same scorers via `protac_synth.chem_scoring.scorer`.
