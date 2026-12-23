#!/usr/bin/env python3
"""Optional user-supplied restricted source ingestion template for 3M-BioKN.

3M-BioKN public releases strictly exclude non-redistributable upstream databases
(such as DrugBank, CTD, STITCH, PharmGKB, HMDB, WHO ATC, ELM, and CovalentInDB)
to respect upstream redistribution licenses.

Authorized users who independently obtain official licensed files from those
providers may use this pure-code template to ingest their own local copies into
their local PostgreSQL 16 instance of 3M-BioKN, with full batch-closure auditing
in ``biokn.ingestion_batches`` and ``biokn.ingestion_quarantine``.

This script contains ZERO restricted data and performs NO external downloads.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import psycopg2


@dataclass
class BatchAudit:
    batch_id: str
    stage: str
    source_name: str
    source_license: str
    source_total: int = 0
    loaded_count: int = 0
    quarantined_count: int = 0
    quarantine_rows: list[tuple[str, str, str, str, str]] = field(default_factory=list)

    def record_quarantine(
        self,
        source_id: str,
        source_relation: str,
        target_id: str,
        assertion_kind: str,
        reason: str,
    ) -> None:
        self.quarantined_count += 1
        self.quarantine_rows.append(
            (source_id, source_relation, target_id, assertion_kind, reason)
        )


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def parse_ctd_chem_gene(path: Path) -> Iterator[dict[str, str]]:
    """Stream records from a user-supplied CTD_chem_gene_ixns TSV(.gz) file."""
    with _open_text(path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            yield {
                "chemical_name": parts[0].strip(),
                "chemical_id": parts[1].strip(),
                "gene_symbol": parts[3].strip(),
                "gene_id": parts[4].strip(),
                "organism_id": parts[7].strip(),
                "interaction_actions": parts[9].strip(),
                "pub_ids": parts[10].strip() if len(parts) > 10 else "",
            }


def parse_stitch_links(path: Path, min_score: int = 700) -> Iterator[dict[str, object]]:
    """Stream human chemical-protein links from a user-supplied STITCH TSV(.gz) file."""
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            score = int(row.get("combined_score", "0") or 0)
            if score < min_score:
                continue
            yield {
                "chemical": (row.get("chemical") or "").strip(),
                "protein": (row.get("protein") or "").strip(),
                "combined_score": score,
            }


def parse_drugbank_xml(path: Path) -> Iterator[dict[str, object]]:
    """Stream basic drug records from a user-supplied official DrugBank XML export."""
    ns = "{http://www.drugbank.ca}"
    context = ET.iterparse(str(path), events=("end",))
    for _event, elem in context:
        if elem.tag != f"{ns}drug":
            continue
        primary_id = None
        for did in elem.findall(f"{ns}drugbank-id"):
            if did.attrib.get("primary") == "true":
                primary_id = (did.text or "").strip()
                break
        name_el = elem.find(f"{ns}name")
        name = (name_el.text or "").strip() if name_el is not None else ""
        smiles = None
        calc_props = elem.find(f"{ns}calculated-properties")
        if calc_props is not None:
            for prop in calc_props.findall(f"{ns}property"):
                kind = prop.findtext(f"{ns}kind", default="")
                if kind == "SMILES":
                    smiles = prop.findtext(f"{ns}value", default="").strip() or None
                    break
        targets = []
        targets_el = elem.find(f"{ns}targets")
        if targets_el is not None:
            for tgt in targets_el.findall(f"{ns}target"):
                poly = tgt.find(f"{ns}polypeptide")
                if poly is not None:
                    uniprot_id = poly.attrib.get("id", "").strip()
                    if uniprot_id:
                        targets.append(uniprot_id)
        if primary_id:
            yield {
                "drugbank_id": primary_id,
                "name": name,
                "smiles": smiles,
                "uniprot_targets": targets,
            }
        elem.clear()


def _write_audit(cur, audit: BatchAudit, schema: str) -> None:
    assert audit.loaded_count + audit.quarantined_count == audit.source_total, (
        "Batch closure invariant violated before insert"
    )
    cur.execute(
        f"""
        INSERT INTO {schema}.ingestion_batches (
            batch_id, stage, source_name, source_license,
            source_total, loaded_count, quarantined_count, verified_by
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (batch_id) DO UPDATE SET
            source_total = EXCLUDED.source_total,
            loaded_count = EXCLUDED.loaded_count,
            quarantined_count = EXCLUDED.quarantined_count,
            verified_at = NOW();
        """,
        (
            audit.batch_id,
            audit.stage,
            audit.source_name,
            audit.source_license,
            audit.source_total,
            audit.loaded_count,
            audit.quarantined_count,
            "optional_restricted_ingest.py",
        ),
    )
    for src_id, rel, tgt_id, kind, reason in audit.quarantine_rows:
        cur.execute(
            f"""
            INSERT INTO {schema}.ingestion_quarantine (
                batch_id, source_id, source_relation, target_id, assertion_kind, reason
            )
            VALUES (%s, %s, %s, %s, %s, %s);
            """,
            (audit.batch_id, src_id, rel, tgt_id, kind, reason),
        )


def ingest_ctd(cur, path: Path, schema: str, batch_id: str, limit: int | None) -> BatchAudit:
    audit = BatchAudit(
        batch_id=batch_id,
        stage="optional_restricted_ingest",
        source_name="CTD_user_supplied",
        source_license="CTD_local_authorized",
    )
    for idx, rec in enumerate(parse_ctd_chem_gene(path)):
        if limit is not None and idx >= limit:
            break
        audit.source_total += 1
        if rec["organism_id"] != "9606" or not rec["chemical_id"] or not rec["gene_id"]:
            audit.record_quarantine(
                rec["chemical_id"],
                rec["interaction_actions"],
                rec["gene_id"],
                "edge",
                "non_human_or_missing_identifier",
            )
            continue
        cur.execute(
            f"""
            INSERT INTO {schema}.edges (
                source_id, target_id, type, predicate,
                primary_knowledge_source, provided_by,
                is_predicted, is_cross_scale, source_license, props
            )
            VALUES (%s, %s, 'AFFECTS', 'biolink:affects', 'infores:ctd',
                    'CTD_user_supplied', FALSE, TRUE, %s, %s::jsonb);
            """,
            (
                f"MESH:{rec['chemical_id']}",
                f"NCBIGene:{rec['gene_id']}",
                audit.source_license,
                json.dumps({"interaction_actions": rec["interaction_actions"]}),
            ),
        )
        audit.loaded_count += 1
    _write_audit(cur, audit, schema)
    return audit


def ingest_stitch(
    cur, path: Path, schema: str, batch_id: str, min_score: int, limit: int | None
) -> BatchAudit:
    audit = BatchAudit(
        batch_id=batch_id,
        stage="optional_restricted_ingest",
        source_name="STITCH_user_supplied",
        source_license="STITCH_local_authorized",
    )
    for idx, rec in enumerate(parse_stitch_links(path, min_score=min_score)):
        if limit is not None and idx >= limit:
            break
        audit.source_total += 1
        chem = str(rec["chemical"])
        prot = str(rec["protein"])
        if not chem or not prot:
            audit.record_quarantine(chem, "BINDS_TO", prot, "edge", "missing_identifier")
            continue
        cur.execute(
            f"""
            INSERT INTO {schema}.edges (
                source_id, target_id, type, predicate,
                primary_knowledge_source, provided_by,
                is_predicted, is_cross_scale, source_license, has_numeric_evidence, props
            )
            VALUES (%s, %s, 'BINDS_TO', 'biolink:interacts_with', 'infores:stitch',
                    'STITCH_user_supplied', FALSE, TRUE, %s, TRUE, %s::jsonb);
            """,
            (
                f"STITCH:{chem}",
                f"STRING:{prot}",
                audit.source_license,
                json.dumps({"combined_score": rec["combined_score"]}),
            ),
        )
        audit.loaded_count += 1
    _write_audit(cur, audit, schema)
    return audit


def ingest_drugbank(cur, path: Path, schema: str, batch_id: str, limit: int | None) -> BatchAudit:
    audit = BatchAudit(
        batch_id=batch_id,
        stage="optional_restricted_ingest",
        source_name="DrugBank_user_supplied",
        source_license="DrugBank_local_authorized",
    )
    for idx, rec in enumerate(parse_drugbank_xml(path)):
        if limit is not None and idx >= limit:
            break
        audit.source_total += 1
        db_id = f"DrugBank:{rec['drugbank_id']}"
        cur.execute(
            f"""
            INSERT INTO {schema}.nodes (
                id, category, name, provided_by, source_license, props
            )
            VALUES (%s, 'Drug', %s, 'DrugBank_user_supplied', %s, %s::jsonb)
            ON CONFLICT (category, id) DO NOTHING;
            """,
            (
                db_id,
                rec["name"],
                audit.source_license,
                json.dumps({"has_smiles": rec["smiles"] is not None}),
            ),
        )
        for target_acc in rec["uniprot_targets"]:
            cur.execute(
                f"""
                INSERT INTO {schema}.edges (
                    source_id, target_id, type, predicate,
                    primary_knowledge_source, provided_by,
                    is_predicted, is_cross_scale, source_license
                )
                VALUES (%s, %s, 'AFFECTS', 'biolink:affects', 'infores:drugbank',
                        'DrugBank_user_supplied', FALSE, TRUE, %s);
                """,
                (db_id, f"UniProtKB:{target_acc}", audit.source_license),
            )
        audit.loaded_count += 1
    _write_audit(cur, audit, schema)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest user-supplied authorized restricted datasets into a local 3M-BioKN PostgreSQL instance."
    )
    parser.add_argument(
        "--source",
        required=True,
        choices=["drugbank", "ctd", "stitch"],
        help="Upstream restricted source format.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the user-supplied local input file.",
    )
    parser.add_argument(
        "--dsn",
        default=os.environ.get(
            "BIOKN_PG_DSN", "postgresql://biokn:biokn_local_dev@localhost:5432/biokn"
        ),
        help="PostgreSQL connection DSN (defaults to BIOKN_PG_DSN).",
    )
    parser.add_argument(
        "--schema",
        default=os.environ.get("BIOKN_PG_SCHEMA", "biokn"),
        help="Target PostgreSQL schema (default: biokn).",
    )
    parser.add_argument(
        "--batch-id",
        default=None,
        help="Explicit audit batch_id for biokn.ingestion_batches.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=700,
        help="Minimum combined_score for STITCH ingestion (default: 700).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional record limit for smoke-testing ingestion.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Rehearse the entire load in a transaction and ROLLBACK without committing.",
    )
    args = parser.parse_args(argv)

    if not args.input.is_file():
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        return 1

    batch_id = args.batch_id or f"user_{args.source}_{args.input.stem}"
    conn = psycopg2.connect(args.dsn)
    try:
        with conn.cursor() as cur:
            if args.source == "ctd":
                audit = ingest_ctd(cur, args.input, args.schema, batch_id, args.limit)
            elif args.source == "stitch":
                audit = ingest_stitch(
                    cur, args.input, args.schema, batch_id, args.min_score, args.limit
                )
            else:
                audit = ingest_drugbank(cur, args.input, args.schema, batch_id, args.limit)
        if args.dry_run:
            conn.rollback()
            status = "DRY-RUN (rolled back)"
        else:
            conn.commit()
            status = "COMMITTED"
        print(
            f"[{status}] batch={audit.batch_id} total={audit.source_total} "
            f"loaded={audit.loaded_count} quarantined={audit.quarantined_count}"
        )
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
