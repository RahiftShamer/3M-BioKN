"""Release hygiene scanner (Invariant 22).

Scans the entire ``3M-BioKN/`` repository (and optionally ``BIOKN_DATA_DIR``)
to guarantee zero occurrences of:
- Local/NAS absolute filesystem paths
- Non-loopback hardcoded IPv4 addresses
- API key / personal access token prefixes
- Dynamic code execution loaders
- Stale pre-release working names
- CJK Unicode characters
- Python bytecode artifacts (``__pycache__/``, ``*.pyc``, ``*.pyo``) or symlinks
- Leaked filesystem paths, excluded sources, or internal audit tags in Parquet
"""

from __future__ import annotations

import gzip
import os
import re
import sys
import unittest
from pathlib import Path
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
    }
)

WALK_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
    }
)

TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".sql",
        ".sh",
        ".toml",
        ".yml",
        ".yaml",
        ".json",
        ".jsonl",
        ".csv",
        ".md",
        ".txt",
        ".cfg",
        ".ini",
    }
)

EXTRA_TEXT_FILENAMES: frozenset[str] = frozenset(
    {
        "LICENSE",
        "LICENSE-DATA",
        ".gitignore",
    }
)

ALLOWED_IPV4: frozenset[str] = frozenset(
    {
        "127.0.0.1",
        "0.0.0.0",
        "255.255.255.255",
    }
)

ABS_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:mnt|home|Users)/[A-Za-z0-9_.-]+"
)
IPV4_RE = re.compile(
    r"(?<![0-9A-Za-z._])"
    r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
    r"(?![0-9A-Za-z._])"
)
IPV4_BENIGN_PREFIX_RE = re.compile(
    r"(?:doi[:/]|doi\.org/\S*|EC\s+|version\s+)$",
    re.IGNORECASE,
)
API_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,})\b"
)
DYN_EXEC_RE = re.compile(r"(?<![A-Za-z0-9_])exec\s*\(")
STALE_NAME_RE = re.compile(r"\b(?:3M-BioK[GB]|KG[-]RAG)\b", re.IGNORECASE)
CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")

GENERIC_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("abs_local_path", ABS_LOCAL_PATH_RE),
    ("api_key_prefix", API_KEY_RE),
    ("dynamic_exec_call", DYN_EXEC_RE),
    ("stale_working_name", STALE_NAME_RE),
)


def _iter_repo_text_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        name_lower = path.name.lower()
        if (
            name_lower.endswith(".jsonl.gz")
            or path.suffix.lower() in TEXT_SUFFIXES
            or path.name in EXTRA_TEXT_FILENAMES
        ):
            files.append(path)
    return files


def _iter_file_lines(path: Path) -> Iterator[tuple[int, str]]:
    if path.name.lower().endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="strict") as fh:
            for lineno, line in enumerate(fh, start=1):
                yield lineno, line.rstrip("\r\n")
    else:
        content = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(content.splitlines(), start=1):
            yield lineno, line


def _is_non_loopback_ipv4_violation(line: str, match: re.Match[str]) -> bool:
    ip = match.group(0)
    if ip in ALLOWED_IPV4:
        return False
    prefix = line[: match.start()]
    if IPV4_BENIGN_PREFIX_RE.search(prefix):
        return False
    return True


def _has_live_parquet_dir() -> bool:
    raw = os.environ.get("BIOKN_DATA_DIR", "").strip()
    if not raw:
        return False
    p = Path(raw)
    return p.is_dir() and any(p.glob("nodes/*.parquet")) and any(p.glob("edges/*.parquet"))


class TestReleaseHygiene(unittest.TestCase):
    """Invariant 22: generic release hygiene across code, data slices, and Parquet."""

    def test_inv22_zero_forbidden_patterns_across_repo(self) -> None:
        violations: list[str] = []
        for path in _iter_repo_text_files(REPO_ROOT):
            rel = path.relative_to(REPO_ROOT)
            try:
                for lineno, line in _iter_file_lines(path):
                    for label, rx in GENERIC_FORBIDDEN_PATTERNS:
                        if rx.search(line):
                            violations.append(f"{rel}:{lineno}: matched {label}")
                    for m in IPV4_RE.finditer(line):
                        if _is_non_loopback_ipv4_violation(line, m):
                            violations.append(
                                f"{rel}:{lineno}: matched hardcoded_ipv4 ({m.group(0)})"
                            )
            except (UnicodeDecodeError, OSError):
                continue
        self.assertEqual(
            violations,
            [],
            "Release hygiene violations found:\n" + "\n".join(violations[:50]),
        )

    def test_inv22_zero_cjk_characters_across_repo(self) -> None:
        violations: list[str] = []
        for path in _iter_repo_text_files(REPO_ROOT):
            rel = path.relative_to(REPO_ROOT)
            try:
                for lineno, line in _iter_file_lines(path):
                    if CJK_RE.search(line):
                        violations.append(f"{rel}:{lineno}: contains CJK character")
            except (UnicodeDecodeError, OSError):
                continue
        self.assertEqual(
            violations,
            [],
            "CJK characters found in repository:\n" + "\n".join(violations[:50]),
        )

    def test_inv22_no_pycache_or_bytecode_files(self) -> None:
        found: list[str] = []
        cur_tag = getattr(sys.implementation, "cache_tag", None) or ""
        imported_roots = frozenset({"biokn", "tests"})
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT, followlinks=False):
            rel_dir = Path(dirpath).relative_to(REPO_ROOT)
            top = rel_dir.parts[0] if rel_dir.parts else ""
            dirnames[:] = [d for d in dirnames if d not in WALK_SKIP_DIRS]
            if sys.dont_write_bytecode:
                for d in list(dirnames):
                    if d == "__pycache__":
                        found.append(str(rel_dir / d))
                for fn in filenames:
                    if fn.endswith((".pyc", ".pyo")):
                        found.append(str(rel_dir / fn))
            else:
                for d in list(dirnames):
                    if d == "__pycache__" and top not in imported_roots:
                        found.append(str(rel_dir / d))
                for fn in filenames:
                    if fn.endswith((".pyc", ".pyo")):
                        is_current_import_pyc = (
                            top in imported_roots
                            and cur_tag
                            and f".{cur_tag}.pyc" in fn
                        )
                        if not is_current_import_pyc:
                            found.append(str(rel_dir / fn))
        self.assertEqual(
            found,
            [],
            "Bytecode artifacts found in repository:\n" + "\n".join(found[:50]),
        )

    def test_inv22_no_symlinks_in_repo(self) -> None:
        symlinks: list[str] = []
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT, followlinks=False):
            dp = Path(dirpath)
            rel_dir = dp.relative_to(REPO_ROOT)
            kept_dirs: list[str] = []
            for d in dirnames:
                if d in WALK_SKIP_DIRS:
                    continue
                full_d = dp / d
                if full_d.is_symlink():
                    symlinks.append(str(rel_dir / d))
                else:
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs
            for fn in filenames:
                full_f = dp / fn
                if full_f.is_symlink():
                    symlinks.append(str(rel_dir / fn))
        self.assertEqual(
            symlinks,
            [],
            "Symlinks found in repository:\n" + "\n".join(symlinks[:50]),
        )

    def test_inv22_gitignore_preserves_benchmark_parquets(self) -> None:
        gi = REPO_ROOT / ".gitignore"
        self.assertTrue(gi.is_file(), "Missing .gitignore at repository root")
        rules = [
            line.strip()
            for line in gi.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertIn("__pycache__/", rules)
        self.assertIn("data_a3/", rules)
        self.assertNotIn("*.parquet", rules)
        self.assertNotIn("**/*.parquet", rules)

    @unittest.skipUnless(
        _has_live_parquet_dir(),
        "Live BIOKN_DATA_DIR Parquet export not set or incomplete",
    )
    def test_inv22_optional_parquet_data_hygiene(self) -> None:
        import duckdb

        data_dir = Path(os.environ["BIOKN_DATA_DIR"]).resolve()
        nodes_glob = str(data_dir / "nodes" / "*.parquet")
        edges_glob = str(data_dir / "edges" / "*.parquet")
        quarantine_path = data_dir / "ingestion_quarantine.parquet"

        con = duckdb.connect()
        try:
            con.execute("SET enable_progress_bar = false")
            con.execute(f"SET threads = {min(8, os.cpu_count() or 4)}")

            n_counts = con.execute(
                f"""
                WITH n AS (
                    SELECT
                        id,
                        lower(coalesce(provided_by, '')) AS lprov,
                        coalesce(props, '') AS raw_props,
                        lower(coalesce(props, '')) AS lp
                    FROM read_parquet('{nodes_glob}')
                )
                SELECT
                    COUNT(*) FILTER (
                        WHERE contains(raw_props, '/mnt/')
                           OR contains(raw_props, '/home/')
                           OR contains(raw_props, '/Users/')
                    ) AS bad_path,
                    COUNT(*) FILTER (
                        WHERE id LIKE 'KGProt:SLIM_%'
                           OR contains(lp, '"source":"elm"')
                           OR contains(lp, '"source": "elm"')
                           OR contains(lp, 'elm_evidence')
                    ) AS elm_nodes,
                    COUNT(*) FILTER (
                        WHERE contains(lprov, 'icellnet')
                    ) AS icellnet_nodes,
                    COUNT(*) FILTER (
                        WHERE contains(lp, 'niagads')
                           OR contains(lp, 'dorothea_nonacademic')
                           OR contains(lp, 'infores:drugbank')
                           OR (contains(lp, 'cptac') AND regexp_matches(lp, 'cptac[-_]pdac'))
                    ) AS restricted_props
                FROM n
                """
            ).fetchone()
            self.assertIsNotNone(n_counts)
            self.assertEqual(
                n_counts,
                (0, 0, 0, 0),
                f"nodes/*.parquet hygiene violations (bad_path, elm, icellnet, restricted_props)={n_counts}",
            )

            e_counts = con.execute(
                f"""
                WITH e AS (
                    SELECT
                        source_id,
                        target_id,
                        lower(coalesce(primary_knowledge_source, '')) AS lsrc,
                        lower(coalesce(provided_by, '')) AS lprov,
                        coalesce(props, '') AS raw_props,
                        lower(coalesce(props, '')) AS lp
                    FROM read_parquet('{edges_glob}')
                )
                SELECT
                    COUNT(*) FILTER (
                        WHERE contains(raw_props, '/mnt/')
                           OR contains(raw_props, '/home/')
                           OR contains(raw_props, '/Users/')
                    ) AS bad_path,
                    COUNT(*) FILTER (
                        WHERE source_id LIKE 'KGProt:SLIM_%'
                           OR target_id LIKE 'KGProt:SLIM_%'
                           OR contains(raw_props, 'ELM:ELMI')
                    ) AS elm_edges,
                    COUNT(*) FILTER (
                        WHERE lsrc = 'infores:encori' OR lprov = 'encori'
                    ) AS encori_edges,
                    COUNT(*) FILTER (
                        WHERE lsrc = 'infores:ttd' OR lprov = 'ttd'
                    ) AS ttd_edges,
                    COUNT(*) FILTER (
                        WHERE contains(lsrc, 'icellnet') OR contains(lprov, 'icellnet')
                    ) AS icellnet_edges,
                    COUNT(*) FILTER (
                        WHERE contains(lp, 'niagads')
                           OR contains(lp, 'dorothea_nonacademic')
                           OR contains(lp, 'infores:drugbank')
                           OR (contains(lp, 'cptac') AND regexp_matches(lp, 'cptac[-_]pdac'))
                    ) AS restricted_props
                FROM e
                """
            ).fetchone()
            self.assertIsNotNone(e_counts)
            self.assertEqual(
                e_counts,
                (0, 0, 0, 0, 0, 0),
                "edges/*.parquet hygiene violations "
                f"(bad_path, elm, encori, ttd, icellnet, restricted_props)={e_counts}",
            )

            if quarantine_path.is_file():
                q_bad = con.execute(
                    f"""
                    WITH q AS (
                        SELECT
                            coalesce(source_id, '') || ' ' ||
                            coalesce(source_relation, '') || ' ' ||
                            coalesce(target_id, '') || ' ' ||
                            coalesce(reason, '') || ' ' ||
                            coalesce(routing, '') || ' ' ||
                            coalesce(raw_payload, '') AS blob
                        FROM read_parquet('{quarantine_path}')
                    )
                    SELECT COUNT(*)
                    FROM q
                    WHERE contains(blob, '/mnt/')
                       OR contains(blob, '/home/')
                       OR contains(blob, '/Users/')
                       OR regexp_matches(
                            lower(blob),
                            'niagads|dorothea_nonacademic|infores:drugbank|cptac[-_]pdac|pdac[-_]kg|excluded_by_internal|opponent_opt|biokg_etl'
                          )
                    """
                ).fetchone()
                self.assertEqual(
                    q_bad[0],
                    0,
                    f"ingestion_quarantine.parquet hygiene violations: {q_bad[0]} rows",
                )

            batches_path = data_dir / "ingestion_batches.parquet"
            if batches_path.is_file():
                b_bad = con.execute(
                    f"""
                    WITH b AS (
                        SELECT
                            coalesce(batch_id, '') || ' ' ||
                            coalesce(source_name, '') || ' ' ||
                            coalesce(verified_by, '') || ' ' ||
                            coalesce(meta, '') AS blob
                        FROM read_parquet('{batches_path}')
                    )
                    SELECT COUNT(*)
                    FROM b
                    WHERE contains(blob, '/mnt/')
                       OR contains(blob, '/home/')
                       OR contains(blob, '/Users/')
                       OR regexp_matches(
                            lower(blob),
                            'niagads|dorothea_nonacademic|infores:drugbank|cptac[-_]pdac|pdac[-_]kg|excluded_by_internal|opponent_opt|biokg_etl'
                          )
                    """
                ).fetchone()
                self.assertEqual(
                    b_bad[0],
                    0,
                    f"ingestion_batches.parquet hygiene violations: {b_bad[0]} rows",
                )
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
