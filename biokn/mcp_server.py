"""Standard 7-tool stdio MCP server for 3M-BioKN.

Supports both ``mcp >= 2.0`` (``MCPServer``) and ``mcp 1.x`` (``FastMCP``)
via a graceful import shim. All calls are thread-locked, capped by ``--max-calls``
(default 60), truncated at ``--max-chars`` (default 20000), and optionally
recorded to a JSONL audit log.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from biokn.backends import BioKNBackend, create_backend
from biokn.tools import (
    ALL_TOOL_NAMES,
    DEFAULT_MAX_CHARS,
    ToolSuite,
    truncate_text,
)


def _import_mcp_server_class() -> tuple[type[Any], str]:
    try:
        from mcp.server import MCPServer  # type: ignore[attr-defined]

        return MCPServer, "mcp2"
    except ImportError:
        pass
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[import-not-found]

        return MCPServer, "mcp2"
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return FastMCP, "mcp1"
    except ImportError as exc:
        raise ImportError(
            "MCP server requires the 'mcp' package (mcp>=2.0 or mcp 1.x)."
        ) from exc


class BudgetedToolRunner:
    """Thread-safe tool dispatcher with call budget, truncation, and JSONL audit log."""

    def __init__(
        self,
        *,
        max_calls: int = 60,
        max_chars: int = DEFAULT_MAX_CHARS,
        log_path: str | Path | None = None,
    ) -> None:
        self.max_calls = int(max_calls)
        self.max_chars = int(max_chars)
        self.log_path = Path(log_path) if log_path else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._calls = 0

    @property
    def call_count(self) -> int:
        with self._lock:
            return self._calls

    def run(
        self,
        tool_name: str,
        args: dict[str, Any],
        fn: Callable[[], str],
    ) -> str:
        with self._lock:
            self._calls += 1
            n = self._calls
            t0 = time.time()
            exhausted = n > self.max_calls
            if exhausted:
                text = (
                    f"Tool budget exhausted ({self.max_calls} calls). "
                    "Give your final answer now."
                )
            else:
                try:
                    text = fn()
                except Exception as exc:
                    text = f"Query failed: {type(exc).__name__}: {exc}"

            text, truncated = truncate_text(text, max_chars=self.max_chars)
            elapsed = round(time.time() - t0, 3)

            if self.log_path is not None:
                entry = {
                    "t": round(t0, 2),
                    "n": n,
                    "tool": tool_name,
                    "args": args,
                    "chars": len(text),
                    "truncated": truncated,
                    "budget_exhausted": exhausted,
                    "sec": elapsed,
                }
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=True) + "\n")
            return text


def _build_instructions(enabled_tools: Sequence[str]) -> str:
    parts = [
        "Tools over the 3M-BioKN biomedical knowledge network. "
        "find_entity / get_entity / neighbors / edges_between browse entities and edges; "
    ]
    if "perturbation_results" in enabled_tools:
        parts.append(
            "perturbation_results returns measured perturbation -> gene expression results "
            "recorded in this network (if available). "
        )
    if "residues" in enabled_tools:
        parts.append(
            "residues returns per-residue annotations, structures, and homolog conservation "
            "recorded in this network (if available). "
        )
    if "transcripts" in enabled_tools:
        parts.append(
            "transcripts returns transcript and exon structure (and baseline exon PSI) "
            "recorded in this network (if available). "
        )
    parts.append(
        "Tools taking a node id also accept a gene symbol. "
        "Edges marked evidence=predicted come from computational predictions and appear after measured edges."
    )
    return "".join(parts)


def create_mcp_server(
    backend: BioKNBackend,
    *,
    max_calls: int = 60,
    max_chars: int = DEFAULT_MAX_CHARS,
    log_path: str | Path | None = None,
    enabled_tools: Sequence[str] | None = None,
    server_name: str = "3m-biokn",
) -> tuple[Any, BudgetedToolRunner]:
    """Create a configured MCP server exposing the 7 3M-BioKN tools."""
    server_cls, _api_ver = _import_mcp_server_class()
    tools_set = tuple(enabled_tools) if enabled_tools is not None else ALL_TOOL_NAMES
    suite = ToolSuite(backend)
    runner = BudgetedToolRunner(
        max_calls=max_calls, max_chars=max_chars, log_path=log_path
    )
    instructions = _build_instructions(tools_set)
    try:
        mcp = server_cls(server_name, instructions=instructions)
    except TypeError:
        mcp = server_cls(server_name)

    if "find_entity" in tools_set:

        @mcp.tool()
        def find_entity(query: str, limit: int = 10) -> str:
            """Find network nodes by name, gene symbol, or database id (including cross-references such as InChIKeys). Returns id, type, name."""
            return runner.run(
                "find_entity",
                {"query": query, "limit": limit},
                lambda: suite.find_entity(query, limit=limit),
            )

    if "get_entity" in tools_set:

        @mcp.tool()
        def get_entity(id: str) -> str:
            """Return all recorded attributes of one entity. `id`: a node id from find_entity, or a gene symbol."""
            return runner.run(
                "get_entity",
                {"id": id},
                lambda: suite.get_entity(id),
            )

    if "neighbors" in tools_set:

        @mcp.tool()
        def neighbors(
            id: str, relation: str = "", limit: int = 25, offset: int = 0
        ) -> str:
            """Edges touching a node. Without `relation`: counts grouped by relation, direction, neighbor type and evidence. With `relation`: edges of that relation (measured first, predicted last) with source and attributes."""
            return runner.run(
                "neighbors",
                {"id": id, "relation": relation, "limit": limit, "offset": offset},
                lambda: suite.neighbors(id, relation=relation, limit=limit, offset=offset),
            )

    if "edges_between" in tools_set:

        @mcp.tool()
        def edges_between(id_a: str, id_b: str) -> str:
            """Return all edges between two nodes in either direction (measured first, predicted last), with attributes."""
            return runner.run(
                "edges_between",
                {"id_a": id_a, "id_b": id_b},
                lambda: suite.edges_between(id_a, id_b),
            )

    if "perturbation_results" in tools_set:

        @mcp.tool()
        def perturbation_results(
            perturbation: str,
            cell_line: str = "",
            dose_um: float = 0.0,
            time_h: float = 0.0,
            genes: str = "",
            reference: bool = False,
            include_failed_qc: bool = False,
            limit: int = 20,
        ) -> str:
            """Measured perturbation -> gene expression results grouped by experiment and condition. Supports genetic Perturb-seq screens (with |log2FC|>=8 artifact masking and 5-state measured-null vs unmeasured distinction) and LINCS L1000 978-landmark compound signatures."""
            args = {
                "perturbation": perturbation,
                "cell_line": cell_line,
                "dose_um": dose_um,
                "time_h": time_h,
                "genes": genes,
                "reference": reference,
                "include_failed_qc": include_failed_qc,
                "limit": limit,
            }
            return runner.run(
                "perturbation_results",
                args,
                lambda: suite.perturbation_results(
                    perturbation=perturbation,
                    cell_line=cell_line,
                    dose_um=dose_um,
                    time_h=time_h,
                    genes=genes,
                    reference=reference,
                    include_failed_qc=include_failed_qc,
                    limit=limit,
                ),
            )

    if "residues" in tools_set:

        @mcp.tool()
        def residues(
            protein: str, positions: list[int | str] | None = None
        ) -> str:
            """Per-residue protein annotations (domains, sites within +-3, nearest MOD_RES), PDB secondary structure, AlphaFold v6 (pLDDT, DSSP, RSA; predicted), and cross-species homolog conservation (computed). Up to 60 positions or substitutions such as L7P; omit for a whole-protein summary."""
            return runner.run(
                "residues",
                {"protein": protein, "positions": positions},
                lambda: suite.residues(protein, positions=positions),
            )

    if "transcripts" in tools_set:

        @mcp.tool()
        def transcripts(
            query: str,
            compare_with: str = "",
            exons: list[str] | None = None,
        ) -> str:
            """Ensembl 116 transcript structure for a gene or ENST id (with optional `compare_with` exon diff), or exon structural usage and ENCODE baseline PSI when `exons` (up to 20 coordinates or ENSE ids) is given."""
            args = (
                {"query": query, "exons": exons}
                if exons
                else {"query": query, "compare_with": compare_with or None}
            )
            return runner.run(
                "transcripts",
                args,
                lambda: suite.transcripts(query, compare_with=compare_with, exons=exons),
            )

    return mcp, runner


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biokn-mcp-server",
        description="3M-BioKN 7-tool stdio MCP server (DuckDB or PostgreSQL backend).",
    )
    parser.add_argument(
        "--backend",
        choices=("duckdb", "postgres"),
        default=os.environ.get("BIOKN_BACKEND", "duckdb"),
        help="Storage backend (default: BIOKN_BACKEND or 'duckdb').",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("BIOKN_DATA_DIR"),
        help="Parquet export directory for the DuckDB backend (default: BIOKN_DATA_DIR).",
    )
    parser.add_argument(
        "--pg-dsn",
        default=os.environ.get("BIOKN_PG_DSN"),
        help="PostgreSQL connection DSN for the postgres backend (default: BIOKN_PG_DSN).",
    )
    parser.add_argument(
        "--benchmark",
        default="",
        help="Benchmark mask name (P1, P2, P3, M1, M2, M3H, S1, S2, S3, 3M-Chain, or empty).",
    )
    parser.add_argument(
        "--arm",
        default="full",
        help="Ablation or counterfactual arm (default: 'full').",
    )
    parser.add_argument(
        "--cell",
        default=None,
        help="Target cell line for cell-parameterized benchmarks (required for 3M-Chain).",
    )
    parser.add_argument(
        "--qi",
        type=int,
        default=None,
        help="Question index for question-dependent counterfactuals (e.g., swap).",
    )
    parser.add_argument(
        "--masks-file",
        default=None,
        help="Optional explicit path to benchmarks/benchmark_masks.json.",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=60,
        help="Maximum tool calls per session (default: 60).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Maximum characters per tool response before truncation (default: {DEFAULT_MAX_CHARS}).",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Optional JSONL audit log path.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="DuckDB worker threads (default: 2).",
    )
    parser.add_argument(
        "--memory",
        default="2GB",
        help="DuckDB memory limit (default: 2GB).",
    )
    parser.add_argument(
        "--tools",
        default="",
        help="Optional comma-separated subset of tools to register (default: all 7).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    backend_kwargs: dict[str, Any] = {
        "benchmark": args.benchmark,
        "arm": args.arm,
        "cell_line": args.cell,
        "masks_path": args.masks_file,
        "qi": args.qi,
    }
    if args.backend == "duckdb":
        backend_kwargs["threads"] = args.threads
        backend_kwargs["memory_limit"] = args.memory

    backend = create_backend(
        args.backend,
        data_dir=args.data_dir,
        pg_dsn=args.pg_dsn,
        **backend_kwargs,
    )
    enabled = (
        [t.strip() for t in args.tools.split(",") if t.strip()]
        if args.tools
        else None
    )
    mcp, _runner = create_mcp_server(
        backend,
        max_calls=args.max_calls,
        max_chars=args.max_chars,
        log_path=args.log,
        enabled_tools=enabled,
    )
    try:
        mcp.run()
    finally:
        backend.close()


if __name__ == "__main__":
    main()
