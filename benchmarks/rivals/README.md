# Rival Biomedical Knowledge Graph Comparison Scripts

3M-BioKN does **not** redistribute third-party knowledge graph files. These scripts fetch authoritative upstream releases of **Hetionet v1.0**, **PrimeKG** (v2.1, Harvard Dataverse), and **OptimusKG** (v3.2, Harvard Dataverse), convert them into the exact same DuckDB query schema, and expose the identical 7-tool interface used in Paper Table 2 and 3M-Chain.

## Fetch and Build

```bash
# 1. Fetch upstream files directly from GitHub & Harvard Dataverse
bash benchmarks/rivals/fetch_rivals.sh ./data/rivals

# 2. Build standardized comparison databases (applying identical domain scope & predicted-source list)
python benchmarks/rivals/build_rivals.py \
    --raw-dir ./data/rivals \
    --out-dir ./data/rivals_duckdb \
    --scope pert \
    --build-pdb-ss
```

## Unified Interface (`rival_adapters.py`)

`RivalKGAdapter(graph_name, db_dir, scope="pert")` implements all 7 tools (`find_entity`, `get_entity`, `neighbors`, `edges_between`, `perturbation_results`, `residues`, `transcripts`) identically across rival KGs:

- **Hetionet v1.0**: General graph tools + LINCS consensus `CuG`/`CdG`/`Gr>G` links via `perturbation_results` (no cell-line or continuous effect-size resolution).
- **PrimeKG**: General graph tools; perturbation, residue, and transcript layers are absent.
- **OptimusKG**: General graph tools (with binary base64 blobs stripped from `DRG` nodes and grouped `GEN` metadata) + experimental PDB secondary-structure segments via `residues` + canonical transcript IDs and canonical exon coordinates via `transcripts`.

> **Invocation Note:** `RivalKGAdapter` is invoked directly from Python or via a custom MCP server harness rather than through `benchmarks/runners/run_agent.py --arm` (which targets `3m_biokn`, `none`, `train`, and 3M-BioKN ablation arms backed by `biokn.backends.create_backend`).

```python
from benchmarks.rivals.rival_adapters import RivalKGAdapter

adapter = RivalKGAdapter("optimuskg", "./data/rivals_duckdb", scope="pert")
print(adapter.find_entity("ATP1B3"))
print(adapter.transcripts("ATP1B3"))
adapter.close()
```
