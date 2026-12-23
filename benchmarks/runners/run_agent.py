#!/usr/bin/env python3
"""Portable OpenAI-compatible + 3M-BioKN tool-calling agent runner.

Replaces internal harnesses with a clean, self-contained Python runner that:
  - Talks to any OpenAI-compatible Chat Completions endpoint via
    OPENAI_BASE_URL and OPENAI_API_KEY;
  - Exposes the unified 7-tool 3M-BioKN interface via direct in-process
    biokn.tools.ToolSuite OR stdio MCP (biokn.mcp_server);
  - Enforces the uniform 60-call budget and 20,000-char response truncation;
  - Applies exact leakage masks from benchmarks/benchmark_masks.json;
  - Saves complete per-turn reasoning traces (reasoning_content / reasoning),
    tool audit logs, and standardized predictions compatible with
    benchmarks/scoring/score_all.py.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROMPTS_DIR = REPO_ROOT / "benchmarks" / "prompts"
TASKS_DIR = REPO_ROOT / "benchmarks" / "tasks"
MASKS_PATH = REPO_ROOT / "benchmarks" / "benchmark_masks.json"

BENCH_PROPERTY_TOOLS = {
    "P1": ["find_entity", "get_entity", "neighbors", "edges_between", "perturbation_results"],
    "P2": ["find_entity", "get_entity", "neighbors", "edges_between", "perturbation_results"],
    "P3": ["find_entity", "get_entity", "neighbors", "edges_between", "perturbation_results"],
    "M1": ["find_entity", "get_entity", "neighbors", "edges_between", "residues"],
    "M2": ["find_entity", "get_entity", "neighbors", "edges_between", "residues"],
    "M3H": ["find_entity", "get_entity", "neighbors", "edges_between", "residues"],
    "S1": ["find_entity", "get_entity", "neighbors", "edges_between", "transcripts"],
    "S2": ["find_entity", "get_entity", "neighbors", "edges_between", "transcripts"],
    "S3": ["find_entity", "get_entity", "neighbors", "edges_between", "transcripts"],
    "3M-Chain": [
        "find_entity", "get_entity", "neighbors", "edges_between",
        "perturbation_results", "residues", "transcripts",
    ],
}

OPENAI_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "find_entity": {
        "type": "function",
        "function": {
            "name": "mcp__kg__find_entity",
            "description": "Search entities by gene symbol, name, synonym, or external identifier.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Symbol, entity name, or external ID."},
                    "limit": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        },
    },
    "get_entity": {
        "type": "function",
        "function": {
            "name": "mcp__kg__get_entity",
            "description": "Retrieve full attributes and cross-references for an entity ID or unique gene symbol.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    "neighbors": {
        "type": "function",
        "function": {
            "name": "mcp__kg__neighbors",
            "description": "Summarize relation counts (when relation is empty) or paginate edges for an entity. Measured edges always precede predicted edges.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "relation": {"type": "string", "default": ""},
                    "limit": {"type": "integer", "default": 25},
                    "offset": {"type": "integer", "default": 0},
                },
                "required": ["id"],
            },
        },
    },
    "edges_between": {
        "type": "function",
        "function": {
            "name": "mcp__kg__edges_between",
            "description": "Retrieve all direct edges connecting two entities (measured before predicted).",
            "parameters": {
                "type": "object",
                "properties": {
                    "id_a": {"type": "string"},
                    "id_b": {"type": "string"},
                },
                "required": ["id_a", "id_b"],
            },
        },
    },
    "perturbation_results": {
        "type": "function",
        "function": {
            "name": "mcp__kg__perturbation_results",
            "description": "Query genetic (CRISPRi/KO) or compound (LINCS L1000 landmark) perturbation profiles across cell lines, including explicit null results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "perturbation": {"type": "string"},
                    "cell_line": {"type": "string", "default": ""},
                    "dose_um": {"type": "number", "default": 0},
                    "time_h": {"type": "number", "default": 0},
                    "genes": {"type": "string", "default": ""},
                    "reference": {"type": "boolean", "default": False},
                    "include_failed_qc": {"type": "boolean", "default": False},
                    "limit": {"type": "integer", "default": 20},
                },
                "required": ["perturbation"],
            },
        },
    },
    "residues": {
        "type": "function",
        "function": {
            "name": "mcp__kg__residues",
            "description": "Query residue-level 3D structure (AlphaFold pLDDT, DSSP secondary structure, RSA), PDB segments, domains/sites, and cross-species homolog conservation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "protein": {"type": "string"},
                    "positions": {
                        "type": "array",
                        "items": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                    },
                },
                "required": ["protein"],
            },
        },
    },
    "transcripts": {
        "type": "function",
        "function": {
            "name": "mcp__kg__transcripts",
            "description": "Query transcript isoform architecture (UTR/CDS/exon lengths, MANE/canonical status), isoform comparisons, or exon inclusion PSI across ENCODE cell lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "compare_with": {"type": "string", "default": ""},
                    "exons": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
    },
}


# =============================================================================
# Prompt Loading and Per-Benchmark Answer Parsing
# =============================================================================
def _load_gz_jsonl(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_benchmark_prompts(benchmark: str, arm: str, max_calls: int) -> dict[int, dict[str, Any]]:
    instr = json.load(open(PROMPTS_DIR / "tool_instructions.json", encoding="utf-8"))
    use_line = instr["use_line_placeholder"]
    no_tools = arm in ("none", "train")
    para = instr["pure_text"] if no_tools else instr["tools_text_template"].format(k=max_calls)

    fspec = instr["benchmark_prompt_files"][benchmark]
    if benchmark in ("P1", "M3H"):
        fname = fspec["none"] if arm == "none" else fspec["train_and_tools"]
    elif benchmark == "3M-Chain":
        fname = fspec["none"] if arm == "none" else fspec["tools"]
    else:
        fname = fspec["base"]

    records = _load_gz_jsonl(PROMPTS_DIR / fname)
    out: dict[int, dict[str, Any]] = {}
    for rec in records:
        qi = int(rec["qi"])
        if benchmark == "3M-Chain":
            out[qi] = {"qi": qi, "system": "", "user": rec["task"], "meta": rec}
        else:
            user = rec["user"].replace(use_line, para)
            out[qi] = {"qi": qi, "system": rec.get("system", ""), "user": user, "meta": rec}
    return out


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    if not text:
        return objs
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    braced = re.findall(r"\{[^{}]*\}", text)
    for raw in fenced + braced:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                objs.append(obj)
        except json.JSONDecodeError:
            continue
    return objs


def parse_answer(benchmark: str, text: str, expected_keys: list[str] | None = None) -> dict[str, Any] | None:
    if not text:
        return None
    if benchmark == "P1":
        want = {k.upper(): k for k in (expected_keys or [])}
        blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S) or re.findall(r"(\{\s*\"predictions\".*\})", text, re.S)
        for blk in reversed(blocks):
            try:
                preds = json.loads(blk).get("predictions") or []
            except (json.JSONDecodeError, AttributeError):
                continue
            out: dict[str, float] = {}
            for item in preds:
                if not isinstance(item, dict):
                    continue
                nm = str(item.get("perturbation", "")).strip().upper()
                pr = item.get("probability")
                if nm in want and isinstance(pr, (int, float)):
                    val = pr / 100.0 if 1.0 < pr <= 100.0 else float(pr)
                    if 0.0 <= val <= 1.0:
                        out[want[nm]] = val
            if want and len(out) == len(want):
                return out
        return None

    if benchmark == "P3":
        for obj in reversed(_extract_json_objects(text)):
            if "strong" in obj:
                try:
                    return {"strong": min(1.0, max(0.0, float(obj["strong"])))}
                except (TypeError, ValueError):
                    continue
        return None

    if benchmark == "S1":
        for obj in reversed(_extract_json_objects(text)):
            if "answer" in obj:
                ans = str(obj["answer"]).strip().upper().replace("ISOFORM", "").strip()
                if ans in ("A", "B"):
                    res: dict[str, Any] = {"answer": ans}
                    if "confidence" in obj:
                        try:
                            res["confidence"] = min(1.0, max(0.0, float(obj["confidence"])))
                        except (TypeError, ValueError):
                            pass
                    return res
        return None

    if benchmark == "3M-Chain":
        for obj in reversed(_extract_json_objects(text)):
            if {"gene", "exon", "site"} <= set(obj.keys()):
                return {
                    "gene": str(obj["gene"]).strip().upper(),
                    "exon": str(obj["exon"]).strip().upper(),
                    "site": str(obj["site"]).strip().upper(),
                }
        return None

    # Keyed probability-map benchmarks: P2, M1, M2, M3H, S2, S3
    want_list = expected_keys or []
    norm_fn = (lambda s: re.sub(r"\s+", "", str(s).strip().upper())) if benchmark in ("S3", "M3H") else (lambda s: str(s).strip().upper())
    want_map = {norm_fn(k): k for k in want_list}
    for obj in reversed(_extract_json_objects(text)):
        parsed: dict[str, float] = {}
        for k, v in obj.items():
            nk = norm_fn(k)
            if nk in want_map:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if 0.0 <= fv <= 1.0:
                    parsed[want_map[nk]] = fv
        if want_map and len(parsed) == len(want_map):
            return parsed
    return None


def load_expected_keys(benchmark: str) -> dict[int, list[str]]:
    if benchmark == "P1":
        return {qi: json.loads(line)["perturbations"] for qi, line in enumerate(open(TASKS_DIR / "P1" / "questions.jsonl"))}
    if benchmark == "P2":
        return {qi: q["cand_sym"] for qi, q in enumerate(json.load(open(TASKS_DIR / "P2" / "questions.json")))}
    if benchmark == "M1":
        return {
            qi: [s["canonical"] for s in json.loads(line)["substitutions"]]
            for qi, line in enumerate(open(TASKS_DIR / "M1" / "questions.jsonl"))
        }
    if benchmark == "M2":
        df = pd.read_parquet(TASKS_DIR / "M2" / "questions.parquet")
        return {int(qi): list(g["psym"]) for qi, g in df.groupby("qi")}
    if benchmark == "M3H":
        df = pd.read_parquet(TASKS_DIR / "M3H" / "questions.parquet")
        return {int(qi): [f"M{p}" for p in g.sort_values("pos")["pos"]] for qi, g in df.groupby("qi")}
    if benchmark == "S2":
        df = pd.read_parquet(TASKS_DIR / "S2" / "questions.parquet")
        return {int(qi): list(g["partner"]) for qi, g in df.groupby("qi")}
    if benchmark == "S3":
        df = pd.read_parquet(TASKS_DIR / "S3" / "questions.parquet")
        return {int(qi): list(g["label"]) for qi, g in df.groupby("qi")}
    return {}


# =============================================================================
# OpenAI-Compatible Tool-Calling Agent Loop
# =============================================================================
def run_single_question(
    *,
    client: Any,
    model: str,
    benchmark: str,
    arm: str,
    qi: int,
    prompt_item: dict[str, Any],
    expected_keys: list[str] | None,
    backend_kind: str,
    data_dir: str | None,
    pg_dsn: str | None,
    cell_line: str | None,
    max_calls: int,
    max_chars: int,
    max_attempts: int,
    temperature: float | None,
    out_qdir: Path,
) -> dict[str, Any]:
    from biokn.backends import create_backend
    from biokn.mcp_server import BudgetedToolRunner
    from biokn.tools import ToolSuite

    out_qdir.mkdir(parents=True, exist_ok=True)
    no_tools = arm in ("none", "train")
    tool_names = [] if no_tools else BENCH_PROPERTY_TOOLS[benchmark]
    tools_payload = [OPENAI_TOOL_SCHEMAS[t] for t in tool_names]

    t0 = time.time()
    pred = None
    all_steps: list[dict[str, Any]] = []
    tool_calls_total = 0
    attempt_used = 0
    exit_code = 0

    for attempt in range(1, max_attempts + 1):
        attempt_used = attempt
        backend = None
        suite = None
        runner = None
        if not no_tools:
            b_arm = "full" if arm in ("full", "3m_biokn") else arm.replace("3m_biokn_", "")
            backend = create_backend(
                backend_kind,
                data_dir=data_dir,
                pg_dsn=pg_dsn,
                benchmark=benchmark,
                arm=b_arm,
                cell_line=cell_line,
                masks_path=str(MASKS_PATH),
                qi=qi,
            )
            suite = ToolSuite(backend)
            runner = BudgetedToolRunner(
                max_calls=max_calls,
                max_chars=max_chars,
                log_path=out_qdir / "tool_log.jsonl",
            )

        messages: list[dict[str, Any]] = []
        if prompt_item["system"]:
            messages.append({"role": "system", "content": prompt_item["system"]})
        messages.append({"role": "user", "content": prompt_item["user"]})

        final_text = ""
        try:
            for turn in range(max_calls + 5):
                kwargs: dict[str, Any] = {"model": model, "messages": messages}
                if tools_payload:
                    kwargs["tools"] = tools_payload
                if temperature is not None:
                    kwargs["temperature"] = temperature

                resp = client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                msg = choice.message
                reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                content = msg.content or ""
                usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}

                all_steps.append({
                    "attempt": attempt,
                    "turn": turn,
                    "stop": choice.finish_reason,
                    "reasoning": reasoning,
                    "text": content,
                    "usage": usage,
                })

                tcalls = getattr(msg, "tool_calls", None) or []
                if not tcalls:
                    final_text = content
                    break

                messages.append(msg.model_dump(exclude_none=True))
                for tc in tcalls:
                    fn_name = tc.function.name.replace("mcp__kg__", "")
                    try:
                        fn_args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        fn_args = {}
                    assert suite is not None and runner is not None
                    fn = getattr(suite, fn_name, None)
                    if fn is None:
                        result_str = f"Unknown tool: {fn_name}"
                    else:
                        result_str = runner.run(fn_name, fn_args, lambda f=fn, a=fn_args: f(**a))
                    tool_calls_total = runner.call_count
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_str,
                    })
        except Exception as exc:
            exit_code = 1
            all_steps.append({"attempt": attempt, "error": repr(exc)})
        finally:
            if backend is not None:
                backend.close()

        pred = parse_answer(benchmark, final_text, expected_keys)
        if pred is not None:
            exit_code = 0
            break

    elapsed = round(time.time() - t0, 2)
    ans_rec = {
        "exam": benchmark,
        "model": model,
        "arm": arm,
        "qi": qi,
        "pred": pred,
        "tool_calls": tool_calls_total,
        "attempts": attempt_used,
        "exit": exit_code,
        "sec": elapsed,
    }
    (out_qdir / "answer.json").write_text(json.dumps(ans_rec, indent=2) + "\n", encoding="utf-8")
    (out_qdir / "reasoning.json").write_text(
        json.dumps({"exam": benchmark, "arm": arm, "qi": qi, "steps": all_steps}, indent=2) + "\n",
        encoding="utf-8",
    )
    return ans_rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenAI-compatible 3M-BioKN benchmark agent.")
    parser.add_argument("--benchmark", required=True, choices=list(BENCH_PROPERTY_TOOLS.keys()))
    parser.add_argument("--arm", default="3m_biokn", help="Arm name (e.g., none, train, 3m_biokn, 3m_biokn_noP, ...).")
    parser.add_argument("--model", required=True, help="Model ID accepted by OPENAI_BASE_URL.")
    parser.add_argument("--qis", default="", help="Comma-separated question indices (default: benchmark subset).")
    parser.add_argument("--backend", choices=("duckdb", "postgres"), default=os.environ.get("BIOKN_BACKEND", "duckdb"))
    parser.add_argument("--data-dir", default=os.environ.get("BIOKN_DATA_DIR"))
    parser.add_argument("--pg-dsn", default=os.environ.get("BIOKN_PG_DSN"))
    parser.add_argument("--max-calls", type=int, default=60)
    parser.add_argument("--max-chars", type=int, default=20000)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", required=True, help="Output directory for answer.json and reasoning.json traces.")
    args = parser.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("The 'openai' package is required: pip install openai")

    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")
    if not api_key:
        sys.exit("OPENAI_API_KEY environment variable is required.")

    client = OpenAI(api_key=api_key, base_url=base_url)
    prompts = load_benchmark_prompts(args.benchmark, args.arm, args.max_calls)
    exp_keys = load_expected_keys(args.benchmark)

    if args.qis:
        qis = [int(x) for x in args.qis.split(",") if x.strip()]
    elif args.benchmark in ("P1", "M2", "S1"):
        qis = json.load(open(TASKS_DIR / args.benchmark / f"subset_{args.benchmark}.json"))["qis"]
    else:
        qis = sorted(prompts.keys())

    cell_by_qi: dict[int, str] = {}
    if args.benchmark == "3M-Chain":
        qdf = pd.read_parquet(TASKS_DIR / "3M_Chain" / "questions.parquet")
        cell_by_qi = {int(r.qi): str(r.cell) for r in qdf.itertuples()}

    out_root = Path(args.out_dir) / args.benchmark / args.arm
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                run_single_question,
                client=client,
                model=args.model,
                benchmark=args.benchmark,
                arm=args.arm,
                qi=qi,
                prompt_item=prompts[qi],
                expected_keys=exp_keys.get(qi),
                backend_kind=args.backend,
                data_dir=args.data_dir,
                pg_dsn=args.pg_dsn,
                cell_line=cell_by_qi.get(qi),
                max_calls=args.max_calls,
                max_chars=args.max_chars,
                max_attempts=args.max_attempts,
                temperature=args.temperature,
                out_qdir=out_root / str(qi),
            ): qi
            for qi in qis
        }
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            ok_flag = "OK" if rec["pred"] is not None else "NOPARSE"
            print(f"[{args.benchmark}/{args.arm}/q{rec['qi']}] {ok_flag} tools={rec['tool_calls']} sec={rec['sec']}", flush=True)

    results.sort(key=lambda x: x["qi"])
    out_gz = Path(args.out_dir) / f"{args.benchmark}_{args.arm}.jsonl.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        for rec in results:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    print(f"Saved {len(results)} predictions to {out_gz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
