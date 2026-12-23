#!/usr/bin/env python3
"""Unified 7-tool adapter layer for rival biomedical knowledge graphs
(Hetionet v1.0, PrimeKG, OptimusKG).

Exposes the exact same 7-tool query interface as 3M-BioKN so that switching
between 3M-BioKN and any rival KG changes only the backend database while
keeping tool names, sorting (measured before predicted), truncation, and
formatting identical.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb

GEN_FRONT = [
    "symbol", "name", "biotype", "genomic_location", "function_descriptions",
    "subcellular_locations", "constraint_scores", "target_class", "tractability",
    "safety_liabilities", "canonical_transcript", "xrefs", "homologues",
    "associated_proteins",
]
CAP_KEYS = ("transcript_ids", "canonical_exons", "synonyms", "cancer_hallmarks")
LIST_CAP, XREF_CAP, PROT_CAP, HOM_CAP = 20, 200, 30, 60
DRUG_DROP_BINARY = ("mol_image_base64", "mol_file_base64")
HOM_FIELDS = ["species", "homology_type", "target_gene", "query_pct_identity", "target_pct_identity"]
INTERVAL_RE = re.compile(r"^(?:chr)?([0-9XYM]+|MT):([0-9,]+)-([0-9,]+)", re.IGNORECASE)


def _short(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    return text if len(text) <= limit else text[:limit] + "..."


def _cap_list(val: Any, n: int = LIST_CAP) -> Any:
    if isinstance(val, list) and len(val) > n:
        return val[:n] + [f"... {len(val) - n} more ({len(val)} in total)"]
    return val


def _group_by_source(val: Any, cap: int) -> Any:
    if not isinstance(val, list) or not all(isinstance(x, dict) and "id" in x and "source" in x for x in val):
        return val
    grouped: dict[str, list[str]] = {}
    for item in val:
        grouped.setdefault(item["source"], []).append(item["id"])
    return {
        src: (ids[:cap] + [f"... {len(ids) - cap} more ({len(ids)} in total)"]) if len(ids) > cap else ids
        for src, ids in grouped.items()
    }


def _compact_homologues(val: Any) -> Any:
    if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
        return val

    def r1(x: Any) -> Any:
        return round(x, 1) if isinstance(x, (int, float)) else x

    rows = [
        [
            h.get("species_name"),
            h.get("homology_type"),
            h.get("target_gene_symbol") or h.get("target_gene_id"),
            r1(h.get("query_percentage_identity")),
            r1(h.get("target_percentage_identity")),
        ]
        for h in val
    ]
    out: dict[str, Any] = {"fields": HOM_FIELDS, "rows": rows[:HOM_CAP]}
    if len(rows) > HOM_CAP:
        counts: dict[str, int] = {}
        for row in rows:
            htype = str(row[1])
            counts[htype] = counts.get(htype, 0) + 1
        out["note"] = (
            f"first {HOM_CAP} of {len(rows)} homology records; by type: "
            + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        )
    return out


def compact_optimuskg_props(node_type: str, props: str | None) -> str | None:
    """Strip binary base64 blobs from OptimusKG drug nodes and group repetitive
    gene metadata so informative attributes remain within the 20k-char budget."""
    if props is None or node_type not in ("DRG", "GEN"):
        return props
    try:
        data = json.loads(props)
    except (TypeError, ValueError):
        return props
    if not isinstance(data, dict):
        return props
    if node_type == "DRG":
        return json.dumps({k: v for k, v in data.items() if k not in DRUG_DROP_BINARY}, separators=(",", ":"))
    out = {k: data[k] for k in GEN_FRONT if k in data}
    for k, v in data.items():
        if k not in out:
            out[k] = v
    if "xrefs" in out:
        out["xrefs"] = _group_by_source(out["xrefs"], XREF_CAP)
    if "associated_proteins" in out:
        out["associated_proteins"] = _group_by_source(out["associated_proteins"], PROT_CAP)
    if "homologues" in out:
        out["homologues"] = _compact_homologues(out["homologues"])
    for key in CAP_KEYS:
        if key in out:
            out[key] = _cap_list(out[key])
    return json.dumps(out, separators=(",", ":"))


class RivalKGAdapter:
    """Unified 7-tool adapter backed by a local rival KG DuckDB database."""

    def __init__(
        self,
        graph_name: str,
        db_dir: str | Path,
        *,
        scope: str = "pert",
        threads: int = 2,
        memory_limit: str = "2GB",
    ) -> None:
        if graph_name not in ("hetionet", "primekg", "optimuskg"):
            raise ValueError(f"Unsupported rival KG: {graph_name}")
        self.graph_name = graph_name
        self.db_dir = Path(db_dir)
        suffix = f"_{scope}" if scope else ""
        db_path = self.db_dir / f"{graph_name}{suffix}.duckdb"
        if not db_path.exists():
            raise FileNotFoundError(f"Rival KG database not found: {db_path}. Run build_rivals.py first.")

        self.con = duckdb.connect(str(db_path), read_only=True, config={"threads": threads, "memory_limit": memory_limit})
        self._pdb_ss: dict[str, list[dict[str, Any]]] = {}
        self._tr_to_sp: dict[str, str] = {}
        if graph_name == "optimuskg":
            pdb_path = self.db_dir / "optimuskg_pdb_ss.json"
            tr_path = self.db_dir / "optimuskg_acc_to_swissprot.json"
            if pdb_path.exists():
                self._pdb_ss = json.loads(pdb_path.read_text(encoding="utf-8"))
            if tr_path.exists():
                self._tr_to_sp = json.loads(tr_path.read_text(encoding="utf-8"))

    def close(self) -> None:
        self.con.close()

    def _in_scope(self, node_id: str) -> bool:
        return self.con.execute("SELECT 1 FROM nodes WHERE id = ? LIMIT 1", [node_id]).fetchone() is not None

    def _resolve(self, query: str) -> tuple[str | None, str]:
        q = (query or "").strip()
        if self._in_scope(q):
            return q, ""
        rows = self.con.execute(
            "SELECT n.id, n.type, n.name, min(a.rank) AS r "
            "FROM aliases a JOIN nodes n ON n.id = a.id "
            "WHERE a.alias = ? GROUP BY ALL ORDER BY r, n.id LIMIT 11",
            [q.lower()],
        ).fetchall()
        if not rows:
            return None, f"No node {q!r} (try find_entity)."
        best = [r for r in rows if r[3] == rows[0][3]]
        if len(best) == 1:
            return best[0][0], f"[{q} -> {best[0][0]}]\n"
        cand = "\n".join(f"{i}\t{t}\t{n}" for i, t, n, _ in best[:10])
        return None, f"{q!r} matches several nodes; call again with one of these ids:\n{cand}"

    # 1. find_entity
    def find_entity(self, query: str, limit: int = 10) -> str:
        q = query.strip().lower()
        lim = max(1, min(int(limit), 50))
        rows = self.con.execute(
            "SELECT n.id, n.type, n.name, min(a.rank) AS r "
            "FROM aliases a JOIN nodes n ON n.id = a.id "
            "WHERE a.alias = ? GROUP BY ALL ORDER BY r, n.id LIMIT ?",
            [q, lim],
        ).fetchall()
        if not rows:
            rows = self.con.execute("SELECT id, type, name, 0 FROM nodes WHERE id = ? LIMIT 1", [query.strip()]).fetchall()
        if not rows:
            rows = self.con.execute(
                "SELECT n.id, n.type, n.name, min(a.rank) AS r "
                "FROM aliases a JOIN nodes n ON n.id = a.id "
                "WHERE a.alias LIKE ? GROUP BY ALL ORDER BY r, n.id LIMIT ?",
                [q + "%", lim],
            ).fetchall()
        if not rows:
            return f"No node matches {query!r}."
        return "\n".join(f"{i}\t{t}\t{n}" for i, t, n, _ in rows)

    # 2. get_entity
    def get_entity(self, id: str) -> str:
        nid, note = self._resolve(id)
        if nid is None:
            return note
        row = self.con.execute("SELECT id, type, name, props FROM nodes WHERE id = ? LIMIT 1", [nid]).fetchone()
        if not row:
            return f"{note}No node {nid!r}."
        props = compact_optimuskg_props(row[1], row[3]) if self.graph_name == "optimuskg" else row[3]
        return f"{note}id: {row[0]}\ntype: {row[1]}\nname: {row[2]}\nattributes: {props}"

    # 3. neighbors
    def neighbors(self, id: str, relation: str = "", limit: int = 25, offset: int = 0) -> str:
        nid, note = self._resolve(id)
        if nid is None:
            return note
        if not relation:
            rows = self.con.execute(
                """
                WITH x AS (
                  SELECT rel, CASE WHEN undirected THEN 'undirected' ELSE 'out' END AS dir, tgt AS nid, evidence
                  FROM edges_by_src WHERE src = ?
                  UNION ALL
                  SELECT rel, CASE WHEN undirected THEN 'undirected' ELSE 'in' END, src, evidence
                  FROM edges_by_tgt WHERE tgt = ?
                )
                SELECT x.rel, x.dir, n.type, x.evidence, count(*)
                FROM x JOIN nodes n ON n.id = x.nid
                GROUP BY ALL ORDER BY 5 DESC, 1, 2, 3, 4
                """,
                [nid, nid],
            ).fetchall()
            if not rows:
                return f"{note}No edges for {nid!r}."
            body = "\n".join(f"{r}\t{d}\t{t}\t{e or 'unlabeled'}\t{cnt}" for r, d, t, e, cnt in rows)
            return f"{note}relation\tdirection\tneighbor_type\tevidence\tcount\n{body}"

        lim, off = max(1, min(int(limit), 100)), max(0, int(offset))
        rows_all = self.con.execute(
            """
            SELECT x.dir, x.nid, n.type, n.name, x.source, x.evidence, x.props FROM (
              SELECT CASE WHEN undirected THEN 'undirected' ELSE 'out' END AS dir, tgt AS nid, source, evidence, props
              FROM edges_by_src WHERE src = ? AND rel = ?
              UNION ALL
              SELECT CASE WHEN undirected THEN 'undirected' ELSE 'in' END, src, source, evidence, props
              FROM edges_by_tgt WHERE tgt = ? AND rel = ?
            ) x JOIN nodes n ON n.id = x.nid
            ORDER BY (x.evidence = 'predicted'), x.nid, x.source, x.props, x.dir
            """,
            [nid, relation, nid, relation],
        ).fetchall()
        total = len(rows_all)
        page = rows_all[off : off + lim]
        body = "\n".join(
            f"{d}\t{n}\t{t}\t{nm}\t{s}\t{e or ''}\t{_short(p, 400)}"
            for d, n, t, nm, s, e, p in page
        )
        return (
            f"{note}{total} edges; showing {off}-{off + len(page)}\n"
            f"direction\tneighbor_id\tneighbor_type\tneighbor_name\tsource\tevidence\tattributes\n{body}"
        )

    # 4. edges_between
    def edges_between(self, id_a: str, id_b: str) -> str:
        (nid_a, note_a), (nid_b, note_b) = self._resolve(id_a), self._resolve(id_b)
        for nid, note in ((nid_a, note_a), (nid_b, note_b)):
            if nid is None:
                return note
        rows = self.con.execute(
            """
            SELECT * FROM (
              SELECT src, rel, tgt, source, evidence, props FROM edges_by_src WHERE src = ? AND tgt = ?
              UNION ALL
              SELECT src, rel, tgt, source, evidence, props FROM edges_by_src WHERE src = ? AND tgt = ?
            ) ORDER BY (evidence = 'predicted'), rel, src, source, props
            """,
            [nid_a, nid_b, nid_b, nid_a],
        ).fetchall()
        if not rows:
            return f"{note_a}{note_b}No edges between these nodes."
        body = "\n".join(
            f"{s} -[{r}]-> {t}\tsource={so}\tevidence={e or ''}\t{_short(p, 1500)}"
            for s, r, t, so, e, p in rows
        )
        return f"{note_a}{note_b}{body}"

    # 5. perturbation_results
    def perturbation_results(
        self,
        perturbation: str,
        cell_line: str = "",
        dose_um: float = 0.0,
        time_h: float = 0.0,
        genes: str = "",
        reference: bool = False,
        include_failed_qc: bool = False,
        limit: int = 20,
    ) -> str:
        if self.graph_name != "hetionet":
            return "This knowledge graph has no perturbation -> expression results."
        nid, note = self._resolve(perturbation)
        if nid is None:
            return note
        rels = ("upregulates (CuG)", "downregulates (CdG)", "regulates (Gr>G)")
        rows = self.con.execute(
            "SELECT e.rel, n.id, n.name FROM edges_by_src e JOIN nodes n ON n.id = e.tgt "
            "WHERE e.src = ? AND e.rel IN (?, ?, ?) ORDER BY e.rel, n.name",
            [nid, *rels],
        ).fetchall()
        if not rows:
            return f"{note}No Hetionet LINCS consensus expression edges found for {nid}."
        target_filter = {g.strip().upper() for g in genes.split(",") if g.strip()} if genes else set()
        if target_filter:
            rows = [r for r in rows if r[2].upper() in target_filter]
        lim = max(1, min(int(limit), 100))
        lines = [f"{note}Hetionet LINCS consensus links for {nid} (no cell-line or continuous effect size): {len(rows)} total"]
        for rel, tid, tname in rows[:lim]:
            lines.append(f"  {rel}\t{tid}\t{tname}")
        return "\n".join(lines)

    # 6. residues
    def residues(self, protein: str, positions: list[int] | None = None) -> str:
        if self.graph_name != "optimuskg":
            return json.dumps({"available": False, "reason": f"{self.graph_name} has no protein residue or structure views."})
        acc = protein.strip().upper().replace("UNIPROT:", "")
        if acc not in self._pdb_ss and acc in self._tr_to_sp:
            acc = self._tr_to_sp[acc]
        if acc not in self._pdb_ss:
            nid, _ = self._resolve(protein)
            if nid:
                row = self.con.execute("SELECT props FROM nodes WHERE id = ? LIMIT 1", [nid]).fetchone()
                if row and row[0]:
                    ap = json.loads(row[0]).get("associated_proteins") or []
                    for item in ap:
                        cand = item.get("id", "").upper()
                        if cand in self._pdb_ss:
                            acc = cand
                            break
        segs = self._pdb_ss.get(acc, [])
        if not segs:
            return json.dumps({"available": True, "found": False, "query": protein, "reason": "No experimental PDB secondary-structure segments mapped via OptimusKG PDB xrefs."})
        if positions:
            pos_res = {}
            for p in positions:
                hits = [s for s in segs if s["start"] <= int(p) <= s["end"]]
                pos_res[str(p)] = hits
            return json.dumps({"available": True, "found": True, "accession": acc, "source": "OptimusKG PDB xrefs", "positions": pos_res})
        return json.dumps({"available": True, "found": True, "accession": acc, "source": "OptimusKG PDB xrefs", "pdb_segments": segs[:100]})

    # 7. transcripts
    def transcripts(self, query: str, compare_with: str = "", exons: list[str] | None = None) -> str:
        if self.graph_name != "optimuskg":
            return json.dumps({"available": False, "reason": f"{self.graph_name} has no transcript or exon layer."})
        nid, _ = self._resolve(query)
        if nid is None:
            return json.dumps({"available": True, "found": False, "query": query, "reason": "Gene not found in OptimusKG."})
        row = self.con.execute("SELECT id, name, props FROM nodes WHERE id = ? LIMIT 1", [nid]).fetchone()
        if not row or not row[2]:
            return json.dumps({"available": True, "found": False, "query": query})
        props = json.loads(row[2])
        canon_tx = props.get("canonical_transcript")
        canon_exons = props.get("canonical_exons") or []
        tx_ids = props.get("transcript_ids") or []
        if exons:
            parsed_canon = []
            for ex in canon_exons:
                if isinstance(ex, dict) and "start" in ex and "end" in ex:
                    parsed_canon.append((int(ex["start"]), int(ex["end"]), ex.get("id", "")))
            out_ex = []
            for spec in exons[:20]:
                m = INTERVAL_RE.match(spec.strip())
                if not m:
                    out_ex.append({"query": spec, "overlaps_canonical_exon": False})
                    continue
                s0, e0 = int(m.group(2).replace(",", "")), int(m.group(3).replace(",", ""))
                hits = [eid or f"{cs}-{ce}" for cs, ce, eid in parsed_canon if not (ce < s0 or cs > e0)]
                out_ex.append({"query": spec, "overlaps_canonical_exon": bool(hits), "matching_canonical_exons": hits})
            return json.dumps({
                "available": True, "gene_id": row[0], "symbol": row[1],
                "canonical_transcript": canon_tx, "n_canonical_exons": len(canon_exons),
                "note": "OptimusKG stores canonical exon coordinates only (no cross-cell-line PSI).",
                "exons": out_ex,
            })
        return json.dumps({
            "available": True, "gene_id": row[0], "symbol": row[1],
            "canonical_transcript": canon_tx, "transcript_ids": tx_ids[:40],
            "n_transcripts": len(tx_ids), "n_canonical_exons": len(canon_exons),
            "note": "OptimusKG stores transcript IDs and canonical exon coordinates as gene attributes without isoform UTR/CDS architecture.",
        })
