#!/usr/bin/env bash
# Load 3M-BioKN public release Parquet/CSV tables (or pg_dump archive) into PostgreSQL 16.
#
# Environment variables:
#   BIOKN_PG_DSN    PostgreSQL connection URI (default: postgresql://biokn:biokn_local_dev@localhost:5432/biokn)
#   BIOKN_DATA_DIR  Directory containing release Parquet/CSV files or 3m_biokn_public.dump
#   BIOKN_SCHEMA    Target PostgreSQL schema (must be 'biokn'; fixed by sql/001..004)
#   PYTHON_BIN      Python interpreter with duckdb and psycopg2 (default: python3)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SQL_DIR="${REPO_ROOT}/sql"

BIOKN_PG_DSN="${BIOKN_PG_DSN:-postgresql://biokn:biokn_local_dev@localhost:5432/biokn}"
BIOKN_DATA_DIR="${1:-${BIOKN_DATA_DIR:-}}"
BIOKN_SCHEMA="${BIOKN_SCHEMA:-biokn}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${BIOKN_SCHEMA}" != "biokn" ]]; then
    echo "ERROR: BIOKN_SCHEMA='${BIOKN_SCHEMA}' is not supported; sql/001..004 define the canonical 'biokn' schema and biokn.* functions." >&2
    exit 1
fi

if [[ -z "${BIOKN_DATA_DIR}" ]]; then
    echo "ERROR: BIOKN_DATA_DIR must be set (or passed as the first argument)." >&2
    exit 1
fi

if [[ ! -d "${BIOKN_DATA_DIR}" ]]; then
    echo "ERROR: BIOKN_DATA_DIR does not exist: ${BIOKN_DATA_DIR}" >&2
    exit 1
fi

# Optional pg_restore fast path if a custom-format dump is provided directly.
DUMP_FILE="${BIOKN_DATA_DIR}/3m_biokn_public.dump"
if [[ -f "${DUMP_FILE}" && "${BIOKN_FORCE_PARQUET:-0}" != "1" ]]; then
    echo "[load_postgres] Found custom dump ${DUMP_FILE}; restoring via pg_restore..."
    pg_restore --no-owner --no-privileges --clean --if-exists -d "${BIOKN_PG_DSN}" "${DUMP_FILE}"
else
    echo "[load_postgres] Applying DDL and reasoning functions (${SQL_DIR}/001..004)..."
    for sql_file in \
        "${SQL_DIR}/001_enums_and_scales.sql" \
        "${SQL_DIR}/002_core_network.sql" \
        "${SQL_DIR}/003_attributes_and_views.sql" \
        "${SQL_DIR}/004_reasoning_functions.sql"
    do
        echo "  -> $(basename "${sql_file}")"
        psql "${BIOKN_PG_DSN}" -v ON_ERROR_STOP=1 -f "${sql_file}" >/dev/null
    done

    echo "[load_postgres] Bulk loading Parquet/CSV tables from ${BIOKN_DATA_DIR}..."
    "${PYTHON_BIN}" - "${BIOKN_PG_DSN}" "${BIOKN_DATA_DIR}" "${BIOKN_SCHEMA}" <<'PY'
import glob
import gzip
import io
import os
import sys
import duckdb
import psycopg2

dsn, data_dir, schema = sys.argv[1], sys.argv[2], sys.argv[3]

# Dependency-safe loading order matching 001..003 foreign keys.
TABLE_ORDER = [
    "biokn_release",
    "regimes",
    "relation_types",
    "studies",
    "view_types",
    "nodes",
    "node_aliases",
    "edges",
    "relation_posteriors",
    "ingestion_batches",
    "ingestion_quarantine",
    "entity_attribute_summaries",
    "exon_psi",
    "molecular_views",
    "protein_features",
    "transcripts",
    "exons",
    "transcript_parts",
    "perturbation_axis",
    "perturbation_screens",
    "perturbation_profiles",
    "perturbation_observations",
    "perturbation_bench_dense",
    "lincs_compounds",
    "lincs_signatures",
    "lincs_lm_genes",
    "context_similarity",
]


def find_table_files(root: str, table: str) -> list[str]:
    candidates = [
        os.path.join(root, f"{table}.parquet"),
        os.path.join(root, f"{table}.csv"),
        os.path.join(root, f"{table}.csv.gz"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return [path]
    sub_dir = os.path.join(root, table)
    if os.path.isdir(sub_dir):
        files = sorted(
            glob.glob(os.path.join(sub_dir, "*.parquet"))
            + glob.glob(os.path.join(sub_dir, "*.csv"))
            + glob.glob(os.path.join(sub_dir, "*.csv.gz"))
        )
        if files:
            return files
    return []


def format_pg_array(val) -> str:
    if val is None:
        return ""
    escaped = []
    for item in val:
        if item is None:
            escaped.append("NULL")
        elif isinstance(item, bool):
            escaped.append("true" if item else "false")
        elif isinstance(item, (int, float)):
            escaped.append(str(item))
        else:
            s = str(item).replace("\\", "\\\\").replace('"', '\\"')
            escaped.append(f'"{s}"')
    return "{" + ",".join(escaped) + "}"


def iter_arrow_batches(rel, batch_size: int):
    if hasattr(rel, "to_arrow_reader"):
        return rel.to_arrow_reader(batch_size=batch_size)
    return rel.fetch_arrow_reader(batch_size=batch_size)


def copy_parquet_via_duckdb(cur, ddb, table: str, parquet_path: str) -> int:
    rel = ddb.read_parquet(parquet_path)
    cols = rel.columns
    col_types = dict(zip(cols, [str(t) for t in rel.dtypes]))
    has_list_or_blob = any(
        ("[" in t or "LIST" in t or "BLOB" in t) for t in col_types.values()
    )

    preseeded = {"regimes", "relation_types", "view_types"}
    col_list = ", ".join(f'"{c}"' for c in cols)
    target_rel = f'"{schema}"."{table}"'
    if table in preseeded:
        stg = f"_stg_{table}"
        cur.execute(f'DROP TABLE IF EXISTS "{stg}"; CREATE TEMP TABLE "{stg}" (LIKE "{schema}"."{table}" INCLUDING DEFAULTS) ON COMMIT DROP;')
        target_rel = f'"{stg}"'
    copy_sql = (
        f"COPY {target_rel} ({col_list}) "
        f"FROM STDIN WITH (FORMAT csv, HEADER true, NULL '\\N')"
    )

    if not has_list_or_blob:
        tmp_csv = io.StringIO()
        import csv

        writer = csv.writer(tmp_csv, lineterminator="\n")
        writer.writerow(cols)
        batch_rows = 0
        total = 0
        reader = iter_arrow_batches(rel, batch_size=50000)
        for batch in reader:
            rows = batch.to_pylist()
            for r in rows:
                writer.writerow(["\\N" if r[c] is None else r[c] for c in cols])
                batch_rows += 1
                total += 1
            if batch_rows >= 50000:
                tmp_csv.seek(0)
                cur.copy_expert(copy_sql, tmp_csv)
                tmp_csv = io.StringIO()
                writer = csv.writer(tmp_csv, lineterminator="\n")
                writer.writerow(cols)
                batch_rows = 0
        if batch_rows > 0:
            tmp_csv.seek(0)
            cur.copy_expert(copy_sql, tmp_csv)
        if table in preseeded:
            cur.execute(f'INSERT INTO "{schema}"."{table}" ({col_list}) SELECT {col_list} FROM "{stg}" ON CONFLICT DO NOTHING;')
        return total

    import csv

    tmp_csv = io.StringIO()
    writer = csv.writer(tmp_csv, lineterminator="\n")
    writer.writerow(cols)
    batch_rows = 0
    total = 0
    reader = iter_arrow_batches(rel, batch_size=20000)
    for batch in reader:
        rows = batch.to_pylist()
        for r in rows:
            out = []
            for c in cols:
                v = r[c]
                if v is None:
                    out.append("\\N")
                elif isinstance(v, list):
                    out.append(format_pg_array(v))
                elif isinstance(v, (bytes, bytearray)):
                    out.append("\\x" + bytes(v).hex())
                else:
                    out.append(v)
            writer.writerow(out)
            batch_rows += 1
            total += 1
        if batch_rows >= 20000:
            tmp_csv.seek(0)
            cur.copy_expert(copy_sql, tmp_csv)
            tmp_csv = io.StringIO()
            writer = csv.writer(tmp_csv, lineterminator="\n")
            writer.writerow(cols)
            batch_rows = 0
    if batch_rows > 0:
        tmp_csv.seek(0)
        cur.copy_expert(copy_sql, tmp_csv)
    if table in preseeded:
        cur.execute(f'INSERT INTO "{schema}"."{table}" ({col_list}) SELECT {col_list} FROM "{stg}" ON CONFLICT DO NOTHING;')
    return total


def copy_csv_file(cur, table: str, csv_path: str) -> None:
    opener = gzip.open if csv_path.endswith(".gz") else open
    with opener(csv_path, "rt", encoding="utf-8") as fh:
        header = fh.readline().strip()
        cols = [c.strip().strip('"') for c in header.split(",")]
        col_list = ", ".join(f'"{c}"' for c in cols)
        copy_sql = (
            f'COPY "{schema}"."{table}" ({col_list}) '
            f"FROM STDIN WITH (FORMAT csv, HEADER false)"
        )
        cur.copy_expert(copy_sql, fh)


conn = psycopg2.connect(dsn)
ddb = duckdb.connect(":memory:")
loaded_tables = []

try:
    with conn:
        with conn.cursor() as cur:
            cur.execute(f'SET search_path TO "{schema}", public;')
            for table in TABLE_ORDER:
                files = find_table_files(data_dir, table)
                if not files:
                    continue
                for path in files:
                    if path.endswith(".parquet"):
                        n = copy_parquet_via_duckdb(cur, ddb, table, path)
                        print(f"  loaded {table} <- {os.path.basename(path)} ({n} rows)")
                    else:
                        copy_csv_file(cur, table, path)
                        print(f"  loaded {table} <- {os.path.basename(path)}")
                loaded_tables.append(table)
    conn.autocommit = True
    with conn.cursor() as cur:
        for table in loaded_tables:
            cur.execute(f'ANALYZE "{schema}"."{table}";')
finally:
    ddb.close()
    conn.close()
PY
fi

echo "[load_postgres] Validating ingestion_batches closure..."
psql "${BIOKN_PG_DSN}" -v ON_ERROR_STOP=1 <<SQL
SET search_path TO ${BIOKN_SCHEMA}, public;
DO \$\$
DECLARE
    bad_batches BIGINT;
    total_batches BIGINT;
BEGIN
    SELECT COUNT(*),
           COUNT(*) FILTER (WHERE loaded_count + quarantined_count <> source_total)
      INTO total_batches, bad_batches
      FROM ingestion_batches;
    IF bad_batches > 0 THEN
        RAISE EXCEPTION 'ingestion_batches closure check FAILED: % violating batches', bad_batches;
    END IF;
    RAISE NOTICE 'ingestion_batches closure PASSED (% audited batches).', total_batches;
END
\$\$;
SQL

echo "[load_postgres] Done."
