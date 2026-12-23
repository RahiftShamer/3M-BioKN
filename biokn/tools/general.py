"""General 4 graph-browsing tools for 3M-BioKN.

- ``find_entity(backend, query, limit=10)``
- ``get_entity(backend, id)``
- ``neighbors(backend, id, relation="", limit=25, offset=0)``
- ``edges_between(backend, id_a, id_b)``
"""

from __future__ import annotations

from biokn.backends.base import BioKNBackend

from .serialize import (
    format_edges_between,
    format_find_entity,
    format_get_entity,
    format_neighbors_edges,
    format_neighbors_summary,
    format_resolve_error,
)


def find_entity(backend: BioKNBackend, query: str, limit: int = 10) -> str:
    """Find network nodes by name, gene symbol, or database identifier."""
    hits = backend.find_entity(query, limit=limit)
    return format_find_entity(query, hits)


def get_entity(backend: BioKNBackend, id: str) -> str:
    """Return all non-internal attributes of a single node (accepts ID or alias)."""
    rec, res = backend.get_entity(id)
    if rec is None:
        return format_resolve_error(res)
    return format_get_entity(rec, res)


def neighbors(
    backend: BioKNBackend,
    id: str,
    relation: str = "",
    limit: int = 25,
    offset: int = 0,
) -> str:
    """Summarize or paginate edges touching ``id`` (measured before predicted)."""
    res = backend.resolve_entity(id)
    if res.node_id is None:
        return format_resolve_error(res)
    rel = (relation or "").strip()
    if not rel:
        summary = backend.neighbors_summary(res.node_id)
        return format_neighbors_summary(res.node_id, summary, note=res.note)
    off = max(0, int(offset or 0))
    total, rows = backend.neighbors_edges(res.node_id, rel, limit=limit, offset=off)
    return format_neighbors_edges(total, rows, offset=off, note=res.note)


def edges_between(backend: BioKNBackend, id_a: str, id_b: str) -> str:
    """Return all edges between two nodes in either direction (measured before predicted)."""
    res_a = backend.resolve_entity(id_a)
    if res_a.node_id is None:
        return format_resolve_error(res_a)
    res_b = backend.resolve_entity(id_b)
    if res_b.node_id is None:
        return format_resolve_error(res_b)
    rows = backend.edges_between(res_a.node_id, res_b.node_id)
    return format_edges_between(rows, note=res_a.note + res_b.note)
