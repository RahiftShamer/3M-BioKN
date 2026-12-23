#!/usr/bin/env python3
"""Build standardized local DuckDB comparison graphs and alias indices for
Hetionet v1.0, PrimeKG, and OptimusKG from files fetched via fetch_rivals.sh.

Applies the exact same molecular/cellular/chemical scope layers and fixed
predicted-source list from benchmarks/benchmark_masks.json as 3M-BioKN.
Optionally resolves OptimusKG PDB cross-references to residue-level secondary
structure segments via the PDBe REST API.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
MASKS_PATH = REPO_ROOT / "benchmarks" / "benchmark_masks.json"

HETIONET_METAEDGE = {
    "AdG": "downregulates", "AeG": "expresses", "AuG": "upregulates", "CbG": "binds",
    "CcSE": "causes", "CdG": "downregulates", "CpD": "palliates", "CrC": "resembles",
    "CtD": "treats", "CuG": "upregulates", "DaG": "associates", "DdG": "downregulates",
    "DlA": "localizes", "DpS": "presents", "DrD": "resembles", "DuG": "upregulates",
    "GcG": "covaries", "GiG": "interacts", "GpBP": "participates", "GpCC": "participates",
    "GpMF": "participates", "GpPW": "participates", "Gr>G": "regulates", "PCiC": "includes",
}
GENE_KEY = {
    "primekg": ("entrez", "gene/protein:{}"),
    "hetionet": ("entrez", "Gene::{}"),
    "optimuskg": ("ensg", "{}"),
}


def load_masks() -> tuple[list[str], dict[str, set[str]]]:
    m = json.load(open(MASKS_PATH, encoding="utf-8"))
    pred_sources = m["shared_constants"]["PRED_SOURCES"]
    scopes = {k: set(v) for k, v in m["shared_constants"]["SCOPE_LAYERS"].items()}
    return pred_sources, scopes


def load_hgnc_aliases(hgnc_tsv: Path) -> pd.DataFrame:
    df = pd.read_csv(hgnc_tsv, sep="\t", dtype=str)
    df = df[df["status"] == "Approved"]
    rows = []
    for hid, sym, ez, en, pv, al in zip(
        df["hgnc_id"], df["symbol"], df["entrez_id"],
        df["ensembl_gene_id"], df["prev_symbol"], df["alias_symbol"],
    ):
        names = [sym] + [x for col in (pv, al) if isinstance(col, str) for x in col.split("|")]
        for nm in names:
            rows.append((
                nm.lower(),
                hid,
                ez if isinstance(ez, str) else None,
                en if isinstance(en, str) else None,
                nm == sym,
            ))
    return pd.DataFrame(rows, columns=["alias", "hgnc", "entrez", "ensg", "approved"])


def _xref_forms_sql(col: str) -> str:
    return (
        f"SELECT lower({col}) AS alias, id FROM xr WHERE {col} <> '' "
        f"UNION SELECT lower(substr({col}, strpos({col}, ':') + 1)), id FROM xr WHERE strpos({col}, ':') > 0"
    )


def _add_optimuskg_rich_aliases(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Index UniProt accessions, InChIKeys, synonyms, trade names, and external IDs
    stored natively in OptimusKG node properties (rank 3, preserving rank 0-2 precedence)."""
    def arr_expr(key: str) -> str:
        return (
            f"CASE WHEN json_type(json_extract(props, '$.{key}')) = 'ARRAY' "
            f"THEN from_json(json_extract(props, '$.{key}'), '[\"JSON\"]') END"
        )

    stats: dict[str, int] = {}
    con.execute(
        f"CREATE TEMP TABLE ap AS "
        f"SELECT id, json_extract_string(x, '$.id') AS acc "
        f"FROM (SELECT id, unnest({arr_expr('associated_proteins')}) AS x "
        f"      FROM nodes WHERE type = 'GEN' AND props IS NOT NULL)"
    )
    con.execute("DELETE FROM ap WHERE acc IS NULL OR acc = ''")
    con.execute("INSERT INTO al SELECT lower(acc), id, 3 FROM ap")
    con.execute("INSERT INTO al SELECT 'uniprot:' || lower(acc), id, 3 FROM ap")
    stats["gene_uniprot_aliases"] = 2 * con.execute("SELECT count(*) FROM ap").fetchone()[0]

    con.execute(
        "CREATE TEMP TABLE xr_ik AS "
        "SELECT id, json_extract_string(props, '$.inchi_key') AS v "
        "FROM nodes WHERE type = 'DRG' AND props IS NOT NULL"
    )
    con.execute("DELETE FROM xr_ik WHERE v IS NULL OR v = ''")
    con.execute("INSERT INTO al SELECT lower(v), id, 3 FROM xr_ik")
    con.execute("INSERT INTO al SELECT 'inchikey:' || lower(v), id, 3 FROM xr_ik")
    stats["drug_inchikey_aliases"] = 2 * con.execute("SELECT count(*) FROM xr_ik").fetchone()[0]

    for field in ("synonyms", "trade_names"):
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE drg_nm AS "
            f"SELECT id, trim(both '\"' FROM CAST(x AS VARCHAR)) AS v "
            f"FROM (SELECT id, unnest({arr_expr(field)}) AS x "
            f"      FROM nodes WHERE type = 'DRG' AND props IS NOT NULL)"
        )
        con.execute("DELETE FROM drg_nm WHERE v IS NULL OR length(trim(v)) < 2")
        con.execute("INSERT INTO al SELECT lower(trim(v)), id, 3 FROM drg_nm")
        con.execute(
            "INSERT INTO al SELECT regexp_replace(lower(v), '[^a-z0-9]', '', 'g'), id, 3 "
            "FROM drg_nm WHERE length(regexp_replace(lower(v), '[^a-z0-9]', '', 'g')) >= 3"
        )
        stats[f"drug_{field}_rows"] = con.execute("SELECT count(*) FROM drg_nm").fetchone()[0]

    con.execute(
        "INSERT INTO al SELECT regexp_replace(lower(name), '[^a-z0-9]', '', 'g'), id, 3 "
        "FROM nodes WHERE type = 'DRG' AND name IS NOT NULL "
        "AND length(regexp_replace(lower(name), '[^a-z0-9]', '', 'g')) >= 3"
    )

    con.execute(
        f"CREATE OR REPLACE TEMP TABLE xr AS "
        f"SELECT id, trim(both '\"' FROM CAST(x AS VARCHAR)) AS v "
        f"FROM (SELECT id, unnest({arr_expr('source_ids')}) AS x "
        f"      FROM nodes WHERE type = 'DRG' AND props IS NOT NULL)"
    )
    con.execute("DELETE FROM xr WHERE v IS NULL OR v = '' OR regexp_matches(v, '^[0-9]+$')")
    con.execute(f"INSERT INTO al SELECT alias, id, 3 FROM ({_xref_forms_sql('v')})")
    stats["drug_source_id_rows"] = con.execute("SELECT count(*) FROM xr").fetchone()[0]
    return stats


def finalize_graph(
    con: duckdb.DuckDBPyConnection,
    name: str,
    hgnc_df: pd.DataFrame,
    pred_sources: list[str],
    scope_types: set[str] | None,
    out_dir: Path,
    scope_tag: str,
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "graph": name,
        "scope": scope_tag,
        "nodes_before_scope": con.execute("SELECT count(*) FROM nodes").fetchone()[0],
        "edges_before_scope": con.execute("SELECT count(*) FROM edges").fetchone()[0],
    }
    if scope_types:
        keep = sorted(scope_types)
        con.execute("DELETE FROM nodes WHERE type NOT IN (" + ",".join("?" * len(keep)) + ")", keep)

    pred_clause = " OR ".join(f"lower(source) LIKE '%{s}%'" for s in pred_sources)
    con.execute(f"UPDATE edges SET evidence = 'predicted' WHERE {pred_clause}")

    n_dup = con.execute("SELECT count(*) - count(DISTINCT id) FROM nodes").fetchone()[0]
    con.execute("CREATE TABLE nodes_u AS SELECT DISTINCT ON (id) * FROM nodes")
    con.execute("DROP TABLE nodes")
    con.execute("ALTER TABLE nodes_u RENAME TO nodes")

    join_kw = "JOIN" if scope_types else "LEFT JOIN"
    con.execute(
        f"CREATE TABLE edges_full AS "
        f"SELECT e.*, s.type AS src_type, s.name AS src_name, t.type AS tgt_type, t.name AS tgt_name "
        f"FROM edges e {join_kw} nodes s ON s.id = e.src {join_kw} nodes t ON t.id = e.tgt"
    )
    con.execute("DROP TABLE edges")
    con.execute("ALTER TABLE edges_full RENAME TO edges")
    con.execute("CREATE TABLE edges_by_src AS SELECT * FROM edges ORDER BY src")
    con.execute("CREATE TABLE edges_by_tgt AS SELECT * FROM edges ORDER BY tgt")
    con.execute("CREATE TABLE nodes_sorted AS SELECT * FROM nodes ORDER BY id")
    con.execute("DROP TABLE nodes")
    con.execute("ALTER TABLE nodes_sorted RENAME TO nodes")

    # Build unified ranked alias table:
    #   rank 0: HGNC approved symbol; rank 1: HGNC previous/alias symbol;
    #   rank 2: node display name;    rank 3: external cross-references / synonyms
    col, fmt = GENE_KEY[name]
    al_df = hgnc_df[hgnc_df[col].notna()].copy()
    al_df["id"] = al_df[col].map(lambda v: fmt.format(v))
    con.register("hg", al_df[["alias", "id", "approved"]])
    con.execute("CREATE TEMP TABLE al(alias VARCHAR, id VARCHAR, rank SMALLINT)")
    con.execute(
        "INSERT INTO al SELECT h.alias, h.id, CASE WHEN h.approved THEN 0 ELSE 1 END "
        "FROM hg h JOIN nodes n ON n.id = h.id"
    )
    con.execute("INSERT INTO al SELECT lower(name), id, 2 FROM nodes WHERE name IS NOT NULL AND name <> ''")

    if name == "optimuskg":
        con.execute(
            "CREATE TEMP TABLE xr AS "
            "SELECT id, json_extract_string(x, '$.source') || ':' || json_extract_string(x, '$.id') AS v "
            "FROM (SELECT id, unnest(CASE WHEN json_type(json_extract(props, '$.xrefs')) = 'ARRAY' "
            "      THEN from_json(json_extract(props, '$.xrefs'), '[\"JSON\"]') END) AS x "
            "      FROM nodes WHERE props IS NOT NULL)"
        )
        con.execute("DELETE FROM xr WHERE v IS NULL OR v = ''")
        con.execute(f"INSERT INTO al SELECT alias, id, 3 FROM ({_xref_forms_sql('v')})")
        stats["extra_aliases"] = _add_optimuskg_rich_aliases(con)

    con.execute(
        "CREATE TABLE aliases AS "
        "SELECT alias, id, min(rank)::SMALLINT AS rank FROM al "
        "WHERE alias IS NOT NULL AND alias <> '' GROUP BY alias, id ORDER BY alias, rank, id"
    )

    stats.update({t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("nodes", "edges", "aliases")})
    stats["duplicate_node_rows_dropped"] = int(n_dup)
    stats["predicted_edges"] = con.execute("SELECT count(*) FROM edges WHERE evidence = 'predicted'").fetchone()[0]
    con.execute("DROP TABLE edges")
    stats["built"] = time.strftime("%Y-%m-%d %H:%M:%S")
    suffix = f"_{scope_tag}" if scope_tag else ""
    (out_dir / f"build_{name}{suffix}.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def _new_db(out_dir: Path, name: str, scope_tag: str) -> duckdb.DuckDBPyConnection:
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{scope_tag}" if scope_tag else ""
    db_path = out_dir / f"{name}{suffix}.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE nodes(id VARCHAR, type VARCHAR, name VARCHAR, props VARCHAR)")
    con.execute(
        "CREATE TABLE edges(src VARCHAR, tgt VARCHAR, rel VARCHAR, source VARCHAR, "
        "evidence VARCHAR, undirected BOOLEAN, props VARCHAR, provided_by VARCHAR)"
    )
    return con


def build_hetionet(raw_dir: Path, out_dir: Path, hgnc_df: pd.DataFrame, pred_sources: list[str], scope_types: set[str] | None, scope_tag: str) -> dict[str, Any]:
    con = _new_db(out_dir, "hetionet", scope_tag)
    nodes_tsv = raw_dir / "hetionet" / "hetionet-v1.0-nodes.tsv"
    edges_sif = raw_dir / "hetionet" / "hetionet-v1.0-edges.sif.gz"
    con.execute(
        f"INSERT INTO nodes SELECT id, kind, name, NULL "
        f"FROM read_csv('{nodes_tsv.as_posix()}', delim='\t', all_varchar=true)"
    )
    me = pd.DataFrame(list(HETIONET_METAEDGE.items()), columns=["metaedge", "verb"])
    con.register("me", me)
    con.execute(
        f"INSERT INTO edges "
        f"SELECT e.source, e.target, m.verb || ' (' || e.metaedge || ')', 'Hetionet', '', "
        f"       e.metaedge IN ('CrC','DrD','GcG','GiG'), json_object('metaedge', e.metaedge)::VARCHAR, 'Hetionet' "
        f"FROM read_csv('{edges_sif.as_posix()}', delim='\t', all_varchar=true) e "
        f"LEFT JOIN me m ON m.metaedge = e.metaedge"
    )
    stats = finalize_graph(con, "hetionet", hgnc_df, pred_sources, scope_types, out_dir, scope_tag)
    con.close()
    return stats


def build_primekg(raw_dir: Path, out_dir: Path, hgnc_df: pd.DataFrame, pred_sources: list[str], scope_types: set[str] | None, scope_tag: str) -> dict[str, Any]:
    con = _new_db(out_dir, "primekg", scope_tag)
    nodes_csv = raw_dir / "primekg" / "nodes.csv"
    edges_csv = raw_dir / "primekg" / "edges.csv"
    con.execute(
        f"INSERT INTO nodes SELECT node_type || ':' || node_id, node_type, node_name, "
        f"json_object('node_source', node_source)::VARCHAR "
        f"FROM read_csv('{nodes_csv.as_posix()}', all_varchar=true)"
    )
    con.execute(
        f"CREATE TEMP TABLE nmap AS SELECT node_index, node_type || ':' || node_id AS id "
        f"FROM read_csv('{nodes_csv.as_posix()}', all_varchar=true)"
    )
    con.execute(
        f"INSERT INTO edges "
        f"SELECT least(x.id, y.id), greatest(x.id, y.id), e.display_relation, 'PrimeKG', '', true, "
        f"       json_object('relation', e.relation)::VARCHAR, 'PrimeKG' "
        f"FROM read_csv('{edges_csv.as_posix()}', all_varchar=true) e "
        f"JOIN nmap x ON x.node_index = e.x_index "
        f"JOIN nmap y ON y.node_index = e.y_index "
        f"GROUP BY 1, 2, 3, 7"
    )
    stats = finalize_graph(con, "primekg", hgnc_df, pred_sources, scope_types, out_dir, scope_tag)
    con.close()
    return stats


def build_optimuskg(raw_dir: Path, out_dir: Path, hgnc_df: pd.DataFrame, pred_sources: list[str], scope_types: set[str] | None, scope_tag: str) -> dict[str, Any]:
    con = _new_db(out_dir, "optimuskg", scope_tag)
    nd = raw_dir / "optimuskg" / "nodes"
    for f in sorted(nd.glob("nodes_*.parquet")):
        con.execute(
            f"INSERT INTO nodes SELECT id, label, "
            f"coalesce(json_extract_string(to_json(properties), '$.symbol'), "
            f"         json_extract_string(to_json(properties), '$.name'), id), "
            f"to_json(properties)::VARCHAR "
            f"FROM read_parquet('{f.as_posix()}')"
        )
    ed = raw_dir / "optimuskg" / "edges"
    for f in sorted(ed.glob("*.parquet")):
        con.execute(
            f"INSERT INTO edges SELECT \"from\", \"to\", relation, "
            f"array_to_string(list_concat(properties.sources.direct, properties.sources.indirect), ','), "
            f"'', undirected, to_json(properties)::VARCHAR, 'OptimusKG' "
            f"FROM read_parquet('{f.as_posix()}')"
        )
    stats = finalize_graph(con, "optimuskg", hgnc_df, pred_sources, scope_types, out_dir, scope_tag)
    con.close()
    return stats


# =============================================================================
# Optional OptimusKG PDB Secondary-Structure Mapping (via PDBe REST API)
# =============================================================================
def _fetch_pdbe_json(url: str, cache_file: Path) -> dict[str, Any] | None:
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        return data
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def build_optimuskg_pdb_segments(raw_dir: Path, out_dir: Path, max_workers: int = 6) -> dict[str, Any]:
    """Map OptimusKG gene PDB xrefs to UniProt residue secondary-structure segments via PDBe API."""
    gene_pq = raw_dir / "optimuskg" / "nodes" / "nodes_gene.parquet"
    cache_dir = out_dir / "pdbe_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    genes = pq.read_table(gene_pq, columns=["id", "properties"]).to_pylist()
    pdb_to_accs: dict[str, set[str]] = collections.defaultdict(set)
    tr_owner: dict[str, set[str]] = collections.defaultdict(set)

    for g in genes:
        props = g.get("properties") or {}
        if isinstance(props, str):
            props = json.loads(props)
        ap = props.get("associated_proteins") or []
        xr = props.get("xrefs") or []
        sp = [x["id"] for x in ap if isinstance(x, dict) and x.get("source") == "uniprot_swissprot"]
        tr = [x["id"] for x in ap if isinstance(x, dict) and x.get("source") == "uniprot_trembl"]
        for t in tr:
            if sp:
                tr_owner[t].add(sp[0])
        pdbs = {str(x["id"]).lower().strip()[:4] for x in xr if isinstance(x, dict) and x.get("source") == "PDB"}
        for pdb_id in pdbs:
            if re.match(r"^[0-9a-z]{4}$", pdb_id):
                pdb_to_accs[pdb_id].update(sp + tr)

    out_segs: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = collections.defaultdict(dict)

    def fetch_one(item: tuple[str, set[str]]) -> tuple[str, list[tuple[str, str, int, int]]]:
        pdb_id, want_accs = item
        sifts = _fetch_pdbe_json(
            f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb_id}",
            cache_dir / f"sifts_{pdb_id}.json",
        )
        ss = _fetch_pdbe_json(
            f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/secondary_structure/{pdb_id}",
            cache_dir / f"ss_{pdb_id}.json",
        )
        if not sifts or not ss:
            return pdb_id, []
        hits: list[tuple[str, str, int, int]] = []
        up_map = (sifts.get(pdb_id) or {}).get("UniProt") or {}
        chains_ss: dict[str, list[tuple[str, int, int]]] = collections.defaultdict(list)
        for mol in (ss.get(pdb_id) or {}).get("molecules") or []:
            for ch in mol.get("chains") or []:
                cid = ch.get("chain_id")
                sec = ch.get("secondary_structure") or {}
                for kind, key in (("helix", "helices"), ("strand", "strands")):
                    for seg in sec.get(key) or []:
                        s0 = (seg.get("start") or {}).get("residue_number")
                        e0 = (seg.get("end") or {}).get("residue_number")
                        if isinstance(s0, int) and isinstance(e0, int):
                            chains_ss[cid].append((kind, s0, e0))
        for acc, info in up_map.items():
            if acc not in want_accs:
                continue
            for m in info.get("mappings") or []:
                cid = m.get("chain_id")
                u0 = m.get("unp_start")
                r0 = (m.get("start") or {}).get("residue_number")
                r1 = (m.get("end") or {}).get("residue_number")
                if not all(isinstance(v, int) for v in (u0, r0, r1)):
                    continue
                for kind, s0, e0 in chains_ss.get(cid, ()):
                    lo, hi = max(s0, r0), min(e0, r1)
                    if lo <= hi:
                        hits.append((acc, kind, u0 + lo - r0, u0 + hi - r0))
        return pdb_id, hits

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for pdb_id, hits in pool.map(fetch_one, sorted(pdb_to_accs.items())):
            for acc, kind, s_pos, e_pos in hits:
                k = (kind, s_pos, e_pos)
                if k not in out_segs[acc]:
                    out_segs[acc][k] = {"type": kind, "start": s_pos, "end": e_pos, "pdb": set()}
                out_segs[acc][k]["pdb"].add(pdb_id.upper())

    final_pdb = {
        acc: [
            {"type": v["type"], "start": v["start"], "end": v["end"], "pdb": sorted(v["pdb"])}
            for v in sorted(d.values(), key=lambda x: (x["start"], x["end"], x["type"]))
        ]
        for acc, d in sorted(out_segs.items())
    }
    trmap = {t: next(iter(sws)) for t, sws in sorted(tr_owner.items()) if len(sws) == 1}
    (out_dir / "optimuskg_pdb_ss.json").write_text(json.dumps(final_pdb), encoding="utf-8")
    (out_dir / "optimuskg_acc_to_swissprot.json").write_text(json.dumps(trmap), encoding="utf-8")
    return {"accessions_with_pdb_segments": len(final_pdb), "trembl_to_swissprot_mapped": len(trmap)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standardized DuckDB graphs for rival KGs.")
    parser.add_argument("--raw-dir", default=os.environ.get("RIVALS_DATA_DIR", "./data/rivals"))
    parser.add_argument("--out-dir", default="./data/rivals_duckdb")
    parser.add_argument("--scope", default="pert", choices=("pert", "full"))
    parser.add_argument("--graphs", nargs="+", default=["hetionet", "primekg", "optimuskg"], choices=("hetionet", "primekg", "optimuskg"))
    parser.add_argument("--build-pdb-ss", action="store_true", help="Also query PDBe API for OptimusKG PDB secondary structure segments.")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    pred_sources, scopes = load_masks()
    hgnc_df = load_hgnc_aliases(raw_dir / "hgnc" / "hgnc_complete_set.txt")
    scope_tag = "pert" if args.scope == "pert" else ""

    builders = {"hetionet": build_hetionet, "primekg": build_primekg, "optimuskg": build_optimuskg}
    for g in args.graphs:
        t0 = time.time()
        st = builders[g](raw_dir, out_dir, hgnc_df, pred_sources, scopes[g] if scope_tag else None, scope_tag)
        print(f"[{g}] built in {time.time() - t0:.1f}s -> nodes={st['nodes']}, edges={st['edges']}, aliases={st['aliases']}")

    if args.build_pdb_ss and "optimuskg" in args.graphs:
        res = build_optimuskg_pdb_segments(raw_dir, out_dir)
        print("[optimuskg_pdb_ss]", res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
