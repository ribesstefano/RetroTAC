# Stock database builders

Helpers that populate the AiZynthFinder SQLite stock database
(`data/external/aizynthfinder_stock.db`) consumed by `get_scores.py` and
`component_routes_scores.py`. Each builder creates one or more tables, each with
`smiles` + `inchi_key` columns and an InChIKey index, compatible with the
[`SQLiteStock`](sqlite_stock.py) adapter.

These are independent and idempotent — load the building-block sources once, then
(re)load the component / vendor tables whenever `component_master.csv` changes.

## Scripts

| Script | Builds table(s) | From |
|--------|-----------------|------|
| [cxsmiles_to_sqlite.py](cxsmiles_to_sqlite.py) | one table per call (`<table_name>`) | a `.cxsmiles` file (ZINC / Enamine REAL subset) |
| [components_to_sqlite.py](components_to_sqlite.py) | `warhead`, `e3_ligase`, `linker` | `component_master.csv` (rows with `final_solved_tag` ∈ {1,2,3}) |
| [csv_to_sqlite.py](csv_to_sqlite.py) | `vendor_stock`, `solved_stock` | `component_master.csv` (vendor / AiZynth-solved columns) |

## Inputs and outputs

| Script | Input | Output (tables in `aizynthfinder_stock.db`) |
|--------|-------|---------------------------------------------|
| `cxsmiles_to_sqlite.py` | `data/external/<subset>.cxsmiles`, `<table_name>` | `<table_name>` |
| `components_to_sqlite.py` | `data/processed/component_master.csv` | `warhead`, `e3_ligase`, `linker` |
| `csv_to_sqlite.py` | `data/processed/component_master.csv` | `vendor_stock`, `solved_stock` |

## Examples

```bash
# Load an Enamine REAL subset into its own table
python src/stock/cxsmiles_to_sqlite.py \
    data/external/enamine_aliphatic_carboxylic_acids.cxsmiles aliphatic_carboxylic_acids \
    --db_path data/external/aizynthfinder_stock.db

# Load solved components and vendor/solved stock (orchestrated)
python scripts/run_data_pipeline.py --only load_components,load_vendor
```
