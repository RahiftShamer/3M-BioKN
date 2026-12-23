"""Text serialization formatters ``ser(S)`` for all 7 3M-BioKN tools.

Matches the 3M-BioKN text serialization contract (paper Section 3.3):
- Explicitly distinguishes measured vs. predicted evidence.
- Preserves biological context (cell line, dose, time), regime, and effect sizes.
- Explicitly distinguishes measured null (``holds_no_effect``), outside-domain
  (``outside_domain``), excluded low-expression artifacts (``|log2FC| >= 8``),
  and unmeasured (``unknown``) states.
- Enforces character-budget truncation with an explicit truncation notice.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from biokn.backends.base import (
    EdgeRow,
    EntityHit,
    EntityRecord,
    NeighborCountRow,
    ResolveResult,
)

DEFAULT_MAX_CHARS = 20000

K562_ONLY_NOTE = (
    "Note: in this knowledge network, genetic perturbation (CRISPR Perturb-seq) "
    "results are recorded only for K562 cells; no other cell line or dataset is recorded.\n"
)


def truncate_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> tuple[str, bool]:
    """Truncate serialized tool output exceeding ``max_chars`` with an explicit marker."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    total = len(text)
    notice = f"\n[truncated: {total} chars total; narrow the query or use offset]"
    return text[:max_chars] + notice, True


def _short(text: str | None, max_len: int) -> str:
    if not text:
        return ""
    return text if len(text) <= max_len else text[:max_len] + "..."


def _fnum(val: Any, nd: int = 2) -> str:
    if val is None:
        return "NA"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "NA"
    if math.isnan(f):
        return "NA"
    return f"{f:.{nd}f}"


def _stat_range(values: Sequence[float], *, nd: int = 3, iqr: bool = False) -> str:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return "NA"
    if iqr:
        return (
            f"median {np.median(arr):.{nd}f} "
            f"(interquartile range {np.quantile(arr, 0.25):.{nd}f}-{np.quantile(arr, 0.75):.{nd}f})"
        )
    return f"median {np.median(arr):.{nd}f} (range {arr.min():.{nd}f}-{arr.max():.{nd}f})"


def _stat_range_int(values: Sequence[float], *, iqr: bool = False) -> str:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return "NA"
    med = f"{float(np.median(arr)):g}"
    if iqr:
        return (
            f"median {med} "
            f"(interquartile range {float(np.quantile(arr, 0.25)):g}-{float(np.quantile(arr, 0.75)):g})"
        )
    return f"median {med} (range {int(arr.min())}-{int(arr.max())})"


# ----------------------------------------------------------------------
# General 4 graph tools
# ----------------------------------------------------------------------
def format_find_entity(query: str, hits: Sequence[EntityHit]) -> str:
    if not hits:
        return f"No node matches {query!r}."
    return "\n".join(f"{h.id}\t{h.type}\t{h.name}" for h in hits)


def format_resolve_error(res: ResolveResult) -> str:
    if res.candidates:
        cand = "\n".join(f"{c.id}\t{c.type}\t{c.name}" for c in res.candidates)
        return f"{res.error}\n{cand}"
    return res.error or "Node not found."


def format_get_entity(record: EntityRecord, res: ResolveResult) -> str:
    attrs_json = json.dumps(record.attributes, sort_keys=True, ensure_ascii=True)
    return (
        f"{res.note}id: {record.id}\n"
        f"type: {record.type}\n"
        f"name: {record.name}\n"
        f"attributes: {attrs_json}"
    )


def format_neighbors_summary(
    node_id: str, rows: Sequence[NeighborCountRow], *, note: str = ""
) -> str:
    if not rows:
        return f"{note}No edges for {node_id!r} (check the id with find_entity)."
    body = "\n".join(
        f"{r.relation}\t{r.direction}\t{r.neighbor_type}\t{r.evidence or 'measured'}\t{r.count}"
        for r in rows
    )
    return f"{note}relation\tdirection\tneighbor_type\tevidence\tcount\n{body}"


def format_neighbors_edges(
    total: int,
    rows: Sequence[EdgeRow],
    *,
    offset: int = 0,
    note: str = "",
) -> str:
    body = "\n".join(
        f"{e.direction}\t{e.neighbor_id}\t{e.neighbor_type}\t{e.neighbor_name}\t"
        f"{e.source}\t{e.evidence or 'measured'}\t{_short(e.props_str, 400)}"
        for e in rows
    )
    return (
        f"{note}{total} edges; showing {offset}-{offset + len(rows)}\n"
        f"direction\tneighbor_id\tneighbor_type\tneighbor_name\tsource\tevidence\tattributes\n"
        f"{body}"
    )


def format_edges_between(rows: Sequence[EdgeRow], *, note: str = "") -> str:
    if not rows:
        return f"{note}No edges between these nodes."
    body = "\n".join(
        f"{e.src} -[{e.rel}]-> {e.tgt}\tsource={e.source}\t"
        f"evidence={e.evidence or 'measured'}\t{_short(e.props_str, 1500)}"
        for e in rows
    )
    return f"{note}{body}"


# ----------------------------------------------------------------------
# Perturbation tool (genetic + compound)
# ----------------------------------------------------------------------
def _format_gene_entry(entry: Mapping[str, Any], mode: str) -> str:
    g = str(entry["gene"])
    state = str(entry["state"])

    if mode in ("noNull", "triple", "tripleR"):
        if state == "significant":
            if mode == "noNull":
                return f"{g}: log2FC {float(entry['log2fc']):+.3f}, padj {float(entry['padj']):.3g}"
            direction = "up" if float(entry["log2fc"]) > 0 else "down"
            return f"{g}: {direction}"
        return f"{g}: no record"

    if mode in ("noEff", "noEffR"):
        if state == "significant":
            direction = "up" if float(entry["log2fc"]) > 0 else "down"
            return f"{g}: {direction}"
        if state in ("measured_null", "measured_null_sparse"):
            return f"{g}: no significant change"
        if state == "outside_domain":
            return f"{g}: outside domain (measured below 5-CPM threshold; not DE-tested)"
        if state == "artifact":
            return f"{g}: excluded (low-expression artifact)"
        return f"{g}: not measured"

    # Full numeric modes (full, fullR, singleK562, noCell)
    if state == "significant":
        return f"{g}: log2FC {float(entry['log2fc']):+.3f}, padj {float(entry['padj']):.3g}"
    if state == "measured_null":
        return (
            f"{g}: log2FC {float(entry['log2fc']):+.3f}, padj {float(entry['padj']):.3g} "
            "(measured; no significant change)"
        )
    if state == "measured_null_sparse":
        return f"{g}: measured, no significant change (tested; padj >= 0.05)"
    if state == "outside_domain":
        return f"{g}: outside domain (measured below 5-CPM threshold; not DE-tested)"
    if state == "artifact":
        return f"{g}: excluded (|log2FC| >= 8)"
    return f"{g}: not measured"


def format_genetic_perturbation(data: Mapping[str, Any]) -> str:
    if not data.get("available", True):
        return str(data.get("reason", "Perturbation results are not available."))
    if data.get("cell_filter_miss"):
        prefix = K562_ONLY_NOTE if data.get("single_k562_only") else ""
        return (
            f"{prefix}No Perturb-seq profile of this gene in a cell line matching "
            f"{data['cell_filter_miss']!r}."
        )
    if not data.get("found"):
        return ""

    mode = str(data.get("mode") or "full")
    sym = str(data.get("symbol") or "")
    gid = str(data.get("gene_id") or "")

    # Pooled modes: noCell / triple / tripleR
    if mode in ("noCell", "triple", "tripleR"):
        pooled = data["pooled"]
        if mode == "noCell":
            intro = (
                f"Genetic perturbation (CRISPR Perturb-seq) results of {sym} ({gid}), pooled: "
                "this network records one combined result per measured gene and does not record "
                "the cell line, dataset or experiment it came from. log2FC = log2 fold change vs "
                "control cells; padj = adjusted p-value. Values with |log2FC| >= 8 are treated as "
                "low-expression artifacts and not counted as significant."
            )
            head = f"- pooled result: {pooled['n_sig']} genes significantly changed"
        else:
            intro = (
                f"Genetic perturbation (CRISPR knockdown) results of {sym} ({gid}): this network "
                "records only which genes changed and in which direction, pooled over experiments; "
                "no effect sizes, p-values, cell lines or datasets are recorded."
            )
            head = f"- pooled result: {pooled['n_sig']} genes recorded as changed"

        lines = [intro]
        if data.get("cell_filter_ignored"):
            lines.append(
                "(The cell line is not recorded for perturbation results in this network, "
                "so the cell_line filter was ignored.)"
            )
        gene_entries = pooled.get("gene_entries") or []
        if gene_entries:
            lines.append(head + "\n  " + "; ".join(_format_gene_entry(e, mode) for e in gene_entries))
        elif mode == "tripleR":
            up_s = "; ".join(x["symbol"] for x in pooled["top_up"]) or "none"
            dn_s = "; ".join(x["symbol"] for x in pooled["top_down"]) or "none"
            lines.append(
                head
                + f"\n  changed up: {pooled['n_sig_up_total']} genes, {len(pooled['top_up'])} shown (alphabetical): {up_s}"
                + f"\n  changed down: {pooled['n_sig_dn_total']} genes, {len(pooled['top_down'])} shown (alphabetical): {dn_s}"
            )
        elif mode == "triple":
            up_s = "; ".join(x["symbol"] for x in pooled["top_up"]) or "none"
            dn_s = "; ".join(x["symbol"] for x in pooled["top_down"]) or "none"
            lines.append(head + f"\n  changed up: {up_s}\n  changed down: {dn_s}")
        else:
            up_s = "; ".join(f"{x['symbol']} ({float(x['log2fc']):+.2f})" for x in pooled["top_up"]) or "none"
            dn_s = "; ".join(f"{x['symbol']} ({float(x['log2fc']):+.2f})" for x in pooled["top_down"]) or "none"
            lines.append(head + f"\n  top up (padj < 0.05): {up_s}\n  top down (padj < 0.05): {dn_s}")
        return "\n".join(lines)

    # Per-profile modes: full / fullR / singleK562 / noEff / noEffR / noNull
    profiles = data.get("profiles") or []
    prefix = K562_ONLY_NOTE if data.get("single_k562_only") else ""
    if mode in ("noEff", "noEffR"):
        intro = (
            f"Genetic perturbation (CRISPR Perturb-seq) profiles of {sym} ({gid}): "
            f"{len(profiles)} profile(s). For each measured gene this network records only "
            "whether its expression changed significantly and in which direction; effect sizes "
            "and p-values are not recorded. Genes whose apparent change is a low-expression "
            "artifact are reported as excluded."
        )
    elif mode == "noNull":
        intro = (
            f"Genetic perturbation (CRISPR Perturb-seq) profiles of {sym} ({gid}): "
            f"{len(profiles)} profile(s). log2FC = log2 fold change vs control cells; "
            "padj = adjusted p-value. Values with |log2FC| >= 8 are treated as low-expression "
            "artifacts and not counted as significant. This network records only genes whose "
            "expression changed significantly; genes that were measured without a significant "
            "change are not recorded."
        )
    else:
        intro = (
            f"Genetic perturbation (CRISPR Perturb-seq) profiles of {sym} ({gid}): "
            f"{len(profiles)} profile(s). log2FC = log2 fold change vs control cells; "
            "padj = adjusted p-value. Values with |log2FC| >= 8 are treated as low-expression "
            "artifacts and not counted as significant."
        )

    lines = [prefix + intro]
    for pr in profiles:
        ds_id = pr["dataset_id"]
        ds_nm = pr.get("dataset_name")
        nm_part = f" ({ds_nm})" if ds_nm and ds_nm != ds_id else ""
        n_sig_str = "NA" if pr.get("n_sig") is None else str(int(pr["n_sig"]))
        head = (
            f"- dataset {ds_id}{nm_part}: cell {pr['cell']}, {pr['regime_kind']}, "
            f"{pr.get('n_cells_pert')} perturbed vs {pr.get('n_cells_ctrl')} control cells, "
            f"knockdown depth {_fnum(pr.get('kd_depth'))}, {n_sig_str} genes significantly changed"
        )
        gene_entries = pr.get("gene_entries") or []
        if gene_entries:
            lines.append(head + "\n  " + "; ".join(_format_gene_entry(e, mode) for e in gene_entries))
        elif mode == "noEffR":
            up_s = "; ".join(x["symbol"] for x in pr["top_up"]) or "none"
            dn_s = "; ".join(x["symbol"] for x in pr["top_down"]) or "none"
            lines.append(
                head
                + f"\n  significantly up: {pr['n_sig_up_total']} genes, {len(pr['top_up'])} shown (alphabetical): {up_s}"
                + f"\n  significantly down: {pr['n_sig_dn_total']} genes, {len(pr['top_down'])} shown (alphabetical): {dn_s}"
            )
        elif mode == "fullR":
            up_s = "; ".join(f"{x['symbol']} ({float(x['log2fc']):+.2f})" for x in pr["top_up"]) or "none"
            dn_s = "; ".join(f"{x['symbol']} ({float(x['log2fc']):+.2f})" for x in pr["top_down"]) or "none"
            lines.append(
                head
                + f"\n  significantly up: {pr['n_sig_up_total']} genes, {len(pr['top_up'])} shown (alphabetical): {up_s}"
                + f"\n  significantly down: {pr['n_sig_dn_total']} genes, {len(pr['top_down'])} shown (alphabetical): {dn_s}"
            )
        elif mode == "noEff":
            up_s = "; ".join(x["symbol"] for x in pr["top_up"]) or "none"
            dn_s = "; ".join(x["symbol"] for x in pr["top_down"]) or "none"
            lines.append(
                head
                + f"\n  most changed, up (significant): {up_s}"
                + f"\n  most changed, down (significant): {dn_s}"
            )
        else:
            up_s = "; ".join(f"{x['symbol']} ({float(x['log2fc']):+.2f})" for x in pr["top_up"]) or "none"
            dn_s = "; ".join(f"{x['symbol']} ({float(x['log2fc']):+.2f})" for x in pr["top_down"]) or "none"
            lines.append(
                head
                + f"\n  top up (padj < 0.05): {up_s}"
                + f"\n  top down (padj < 0.05): {dn_s}"
            )
    return "\n".join(lines)


def format_compound_perturbation(data: Mapping[str, Any]) -> str:
    if not data.get("available", True):
        return str(data.get("reason", "Perturbation results are not available."))
    if not data.get("found"):
        return ""

    intro = (
        f"Compound -> gene expression: LINCS L1000 (2020) bulk transcriptional signatures of "
        f"{data['label']} (matched by {data['matched_by']}; LINCS name {data['cmap_name']}; "
        f"{data['n_pert_ids']} LINCS compound id(s)). Measured genes = the 978 landmark genes "
        "L1000 measures directly (computationally inferred genes are not used). TAS = "
        "transcriptional activity score (0-1; higher = stronger, more reproducible response). "
        "'measured genes with |z| >= 2' = number of landmark genes with |z| >= 2 in a signature "
        f"(level 5). Filter: {data['filter_desc']}."
    )
    if data.get("n_total_signatures", 0) == 0:
        return intro + "\nNo signatures of this compound."

    def _cond_lines() -> str:
        conds = data.get("conditions") or []
        rows = [
            f"{c['cell_iname']} | {_fnum(c['dose_um'], 3)} {c['dose_unit']} | "
            f"{c['itime']} | {c['n']}, {c['n_qc']}"
            for c in conds
        ]
        extra = f"\n... {len(rows) - 200} more conditions" if len(rows) > 200 else ""
        return "\n".join(rows[:200]) + extra

    passed = data.get("passed_signatures") or []
    if not passed:
        return (
            intro
            + "\nNo signatures pass this filter. All signatures of this compound by condition:\n"
            + _cond_lines()
        )

    lines = [intro]
    if not data.get("dose_um") and not data.get("time_h"):
        lines.append(
            "Signatures by condition (cell line | dose | time | n signatures, n passing LINCS QC):\n"
            + _cond_lines()
        )

    cell_line = str(data.get("cell_line") or "")
    if cell_line:
        cn = "".join(ch for ch in cell_line.lower() if ch.isalnum())
        same = [s for s in passed if "".join(ch for ch in s["cell_iname"].lower() if ch.isalnum()) == cn]
        other = [s for s in passed if "".join(ch for ch in s["cell_iname"].lower() if ch.isalnum()) != cn]
        if not same:
            lines.append(f"(1) Same cell line ({cell_line}): no signatures under this filter.")
        else:
            lines.append(
                f"(1) Same cell line ({same[0]['cell_iname']}): {len(same)} signature(s); "
                f"TAS {_stat_range([s['tas'] for s in same if s['tas'] is not None])}; "
                f"measured genes with |z| >= 2: "
                f"{_stat_range_int([s['n_lm_z2'] for s in same if s['n_lm_z2'] is not None])}."
            )
        if not other:
            lines.append("(2) Other cell lines: no signatures under this filter.")
        else:
            counts: dict[str, int] = {}
            for s in other:
                counts[s["cell_iname"]] = counts.get(s["cell_iname"], 0) + 1
            ordered_c = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            cl_str = ", ".join(f"{k} ({v})" for k, v in ordered_c[:8])
            if len(ordered_c) > 8:
                cl_str += f", and {len(ordered_c) - 8} more"
            lines.append(
                f"(2) Other cell lines: {len(other)} signatures in {len(ordered_c)} cell lines "
                f"[{cl_str}]; TAS {_stat_range([s['tas'] for s in other if s['tas'] is not None])}; "
                f"measured genes with |z| >= 2: "
                f"{_stat_range_int([s['n_lm_z2'] for s in other if s['n_lm_z2'] is not None])}."
            )
        ref = data.get("reference")
        if ref is not None:
            if ref.get("n_signatures", 0) > 0:
                lines.append(
                    f"(3) Reference, all compounds in {ref['cell_iname']} under the same filter "
                    f"({ref['n_signatures']} signatures of {ref['n_compounds']} compounds): "
                    f"TAS {_stat_range(ref['tas'], iqr=True)}; measured genes with |z| >= 2: "
                    f"{_stat_range_int(ref['n_lm_z2'], iqr=True)}."
                )
            else:
                lines.append(
                    f"(3) Reference: no signatures of any compound in {cell_line} under this filter."
                )
    else:
        by_cell: dict[str, list[Mapping[str, Any]]] = {}
        for s in passed:
            by_cell.setdefault(s["cell_iname"], []).append(s)
        for c in sorted(by_cell):
            grp = by_cell[c]
            lines.append(
                f"- {c}: {len(grp)} signature(s); "
                f"TAS {_stat_range([s['tas'] for s in grp if s['tas'] is not None])}; "
                f"measured genes with |z| >= 2: "
                f"{_stat_range_int([s['n_lm_z2'] for s in grp if s['n_lm_z2'] is not None])}."
            )
        if data.get("reference") is not None:
            lines.append("(reference needs cell_line)")

    lm_scores = data.get("landmark_scores") or []
    if lm_scores:
        lines.append("Landmark z-scores per signature (non-landmark genes are not measured):")
        for item in lm_scores:
            parts = [
                f"{v['gene']} {float(v['z']):+.2f}" if v["measured"] else f"{v['gene']} not measured"
                for v in item["values"]
            ]
            lines.append(
                f"- {item['sig_id']} ({item['cell_iname']}, {_fnum(item['dose_um'], 3)} "
                f"{item['dose_unit']}, {item['itime']}, TAS {_fnum(item['tas'], 3)}): "
                + "; ".join(parts)
            )
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Residues tool (M)
# ----------------------------------------------------------------------
def _cnt_str(d: Mapping[str, int]) -> str:
    return ", ".join(f"{k}x{v}" for k, v in d.items()) or "-"


def _mut_str(v: Mapping[str, Any]) -> str:
    if not v.get("n"):
        return "no reliably aligned homolog"
    more = int(v["n"]) - len(v.get("homologs") or ())
    return ", ".join(v["homologs"]) + (f" and {more} more" if more > 0 else "")


def format_residues(r: Mapping[str, Any]) -> str:
    if not r.get("available", True):
        return str(r.get("reason", "not available"))
    if not r.get("found", True):
        s = str(r.get("reason", "protein not found"))
        if r.get("candidates"):
            s += " Candidates: " + "; ".join(
                f"{c['accession']} ({c.get('gene_symbol')}, {c.get('entry_name')})"
                for c in r["candidates"]
            )
        return s

    rs = r["resolved"]
    lines = [
        f"Protein {rs['accession']} ({rs.get('entry_name')}, gene {rs.get('gene_symbol')}), "
        f"{rs.get('length')} aa; resolved from {rs['matched']!r} by {rs['how']}."
        + (f" {rs['note']}." if rs.get("note") else "")
    ]
    if "summary" in r:
        lines.append(json.dumps(r["summary"], ensure_ascii=True))

    prev_regs: str | None = None
    for x in r.get("positions", []):
        if "error" in x:
            lines.append(f"Position {x['position']}: {x['error']}")
            continue
        res_part = (
            f" ({x.get('residue_name')}, {x.get('residue')}):"
            if x.get("residue")
            else ":"
        )
        lines.append(f"Position {x['position']}{res_part}")

        if "regions" in x:
            regs = (
                "; ".join(
                    f"{g['type']} {g['note'] or ''} ({g['start']}-{g['end']})".replace("  ", " ")
                    for g in x["regions"]
                )
                or "none"
            )
            lines.append(
                "  regions: "
                + ("same as previous position" if regs == prev_regs and regs != "none" else regs)
            )
            prev_regs = regs
            sites_str = (
                "; ".join(
                    f"{g['type']} {g['note'] or ''} at {g['position']} ({g['offset']:+d})".replace(
                        "  ", " "
                    )
                    + (f" ligand {g['ligand']}" if g.get("ligand") else "")
                    + f" [{g['source']}]"
                    for g in x.get("sites", [])
                )
                or "none"
            )
            lines.append("  sites within +-window: " + sites_str)
            if x.get("site_intervals"):
                lines.append(
                    "  site intervals: "
                    + "; ".join(
                        f"{g['type']} {g['start']}-{g['end']}"
                        + (f" ligand {g['ligand']}" if g.get("ligand") else "")
                        for g in x["site_intervals"]
                    )
                )
            nearest = x.get("nearest_mod_res")
            lines.append(
                "  nearest modified residue (MOD_RES): "
                + (
                    f"{nearest['distance']} residues away (at {nearest['position']})"
                    if nearest
                    else "none annotated"
                )
            )

        if "pdb" in x:
            pdb = x.get("pdb") or []
            pdb_str = "; ".join(
                f"{g['type']} {g['start']}-{g['end']} ({', '.join(g['pdb'])})" for g in pdb
            )
            fallback = "none recorded" if x.get("pdb_removed") else "no segment covering this position"
            lines.append("  experimental structures (PDB): " + (pdb_str or fallback))

        af = x.get("alphafold")
        if af is not None:
            if af.get("available") is False:
                lines.append("  AlphaFold: none recorded")
            else:
                lines.append(
                    f"  AlphaFold (predicted): pLDDT {af['plddt']:.1f} ({af['plddt_band']}); "
                    f"{af['secondary_structure']} ({af['dssp']}); "
                    f"RSA {af['rsa']:.2f} ({af['rsa_band']})"
                )

        hom = x.get("homologs")
        if hom is not None:
            if hom.get("available") is False:
                lines.append("  homologs: none recorded")
            else:
                for rel in ("orthologs", "paralogs"):
                    g = hom[rel]
                    ra = g["reliably_aligned"]
                    s = (
                        f"  {rel} ({g['listed']} listed, {g['aligned']} aligned here): "
                        f"residues {_cnt_str(g['residues'])}; "
                        f"{g['identical_to_human']} identical to human; "
                        f"reliably aligned {ra['n']} ({ra['identical_to_human']} identical)"
                    )
                    if ra.get("members"):
                        s += ": " + ", ".join(
                            f"{m['homolog']} {m['residue']}" for m in ra["members"]
                        )
                    elif ra["n"]:
                        s += f": {_cnt_str(ra['residues'])}"
                    if ra.get("with_mutant_residue"):
                        s += " | mutant residue seen in: " + "; ".join(
                            f"{k}: {_mut_str(v)}" for k, v in ra["with_mutant_residue"].items()
                        )
                    lines.append(s)

    if r.get("note"):
        lines.append(f"[{r['note']}]")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Transcripts & Exons tool (S)
# ----------------------------------------------------------------------
def format_transcripts(r: Mapping[str, Any]) -> str:
    if not r.get("available", True):
        return str(r.get("reason", "not available"))
    if not r.get("found", True):
        s = str(r.get("reason", "not found"))
        if r.get("candidates"):
            s += " Candidates: " + "; ".join(
                f"{c['ensg']} ({c.get('symbol')})" for c in r["candidates"]
            )
        return s

    lines: list[str] = []
    genes = r.get("genes") or ([r["gene"]] if r.get("gene") else [])
    lines.append(
        "Gene: "
        + "; ".join(f"{x.get('symbol')} ({x.get('ensg')})" for x in genes if x)
        + f"; resolved from {r['resolved']['matched']!r}"
    )

    def _one_tx(t: Mapping[str, Any]) -> str:
        tsl = t["tsl"] if t.get("tsl") is not None else "not assigned"
        s = (
            f"- {t['id']} ({t.get('name')}): {t.get('biotype')}; "
            f"Ensembl canonical: {'yes' if t.get('ensembl_canonical') else 'no'}; "
            f"TSL: {tsl}; {t.get('exon_count')} exons; "
            f"mature length {t.get('mature_length')} nt; "
            f"5'UTR {t.get('utr5_length')} nt; "
            f"CDS {t.get('cds_length')} nt ({t.get('cds_aa')} aa); "
            f"3'UTR {t.get('utr3_length')} nt"
        )
        if t.get("exon_ids"):
            s += "; exons: " + ",".join(t["exon_ids"])
        return s

    if "transcripts" in r:
        lines.append(
            f"{r['n_transcripts']} transcripts ({r['n_protein_coding']} protein-coding); "
            f"canonical: {r['canonical_transcript']}"
        )
        lines.extend(_one_tx(t) for t in r["transcripts"])
    elif "transcript" in r:
        lines.append(_one_tx(r["transcript"]))

    comp = r.get("comparison")
    if comp and comp.get("found"):
        lines.append(_one_tx(comp["second_transcript"]))
        lines.append(
            "Comparison: "
            + comp["summary"]
            + f"; shared: {','.join(comp['shared_exon_ids']) or 'none'}"
        )
    elif comp:
        lines.append("Comparison: " + str(comp.get("reason", "")))

    if r.get("note"):
        lines.append(f"[{r['note']}]")
    return "\n".join(lines)


def format_exons(r: Mapping[str, Any]) -> str:
    if not r.get("available", True):
        return str(r.get("reason", "not available"))

    gene_part = (
        "; gene " + ", ".join(r["resolved_gene"]) if r.get("resolved_gene") else ""
    )
    if r.get("psi_removed"):
        lines = [
            f"Exon records (Ensembl 116){gene_part}. "
            "Exon inclusion (PSI) measurements are not recorded in this network."
        ]
    else:
        d = r["psi_dataset"]
        lines = [
            f"Exon records (Ensembl 116){gene_part}. Exon inclusion: {d['source']}, "
            f"{len(d['cell_lines'])} cell lines ({', '.join(d['cell_lines'])}); {d['rule']}."
        ]

    include_low = bool(r.get("include_low_psi"))
    n_cells = len((r.get("psi_dataset") or {}).get("cell_lines") or ())

    def _rec_lines(x: Mapping[str, Any], ind: str = "  ") -> list[str]:
        tx = x.get("transcripts_including") or []
        txs = ", ".join(
            f"{t['id']} ({t['name']}{', canonical' if t.get('canonical') else ''})"
            for t in tx[:12]
        )
        if len(tx) > 12:
            txs += f", and {len(tx) - 12} more"
        psi_high = x.get("psi") or []
        ps = "; ".join(f"{p['cell_line']} {p['psi']:.2f}" for p in psi_high)
        out_l = [
            f"{ind}exon ids: {', '.join(x['exon_ids'])}; gene {x['gene']}; length {x['length']} nt",
            f"{ind}annotation: {x['annotation']}",
            f"{ind}transcripts including it ({len(tx)}): {txs or 'none recorded'}",
            (
                f"{ind}recorded PSI: none recorded"
                if r.get("psi_removed")
                else f"{ind}recorded PSI >= 0.1 ({len(psi_high)} of {n_cells} cell lines): {ps or 'none recorded'}"
            ),
        ]
        if include_low and not r.get("psi_removed"):
            psi_low = x.get("psi_measured_low") or []
            low_s = "; ".join(f"{p['cell_line']} {p['psi']:.3f}" for p in psi_low)
            out_l.append(
                f"{ind}measured low PSI (< 0.1, distinct from unmeasured): {low_s or 'none recorded'}"
            )
        return out_l

    for x in r.get("exons", []):
        if x.get("found"):
            lines.append(f"- {x['query']} -> {x['location']} ({x['match']})")
            lines.extend(_rec_lines(x))
        else:
            lines.append(f"- {x['query']}: {x.get('reason')}")
            for ov in x.get("overlapping", []):
                lines.append(
                    f"  overlapping exon {ov['location']} (overlap {ov['overlap_nt']} nt):"
                )
                lines.extend(_rec_lines(ov, "    "))
            if x.get("same_coordinates_in_other_genes"):
                lines.append(
                    "  (identical coordinates exist in other genes: "
                    + ", ".join(x["same_coordinates_in_other_genes"])
                    + ")"
                )

    if r.get("note"):
        lines.append(f"[{r['note']}]")
    return "\n".join(lines)
