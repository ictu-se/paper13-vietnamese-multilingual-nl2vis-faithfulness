#!/usr/bin/env python3
"""Run local Ollama models on the released NL2Vis faithfulness benchmark."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import requests


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = [
    "gemma3:4b",
    "qwen2.5-coder:7b",
    "mistral:7b",
    "llama3.2:3b",
    "deepseek-coder:6.7b",
    "phi3:mini",
    "qwen2.5:3b",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def existing_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            keys.add((row["model"], row["case_uid"]))
    return keys


def extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            text = match.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def prompt_for(case: dict[str, Any]) -> str:
    columns = case.get("columns") or []
    preview = case.get("preview_rows") or []
    turns = case.get("turns") or []
    return f"""You are an NL2Vis parser. Convert the user request into a chart intent grounded in the provided table schema.

Return only one JSON object with these exact keys:
answerability, chart_type, x, y, color, filters, aggregation, sort, reason.

Rules:
- answerability must be "answerable" or "unanswerable".
- If the request cannot be grounded in the schema, set answerability to "unanswerable" and keep chart_type/x/y/color/aggregation/sort null and filters {{}}.
- Use only field names that appear in the schema.
- Do not invent columns.
- For ambiguous requests, choose a reasonable grounded visualization and explain briefly in reason.
- filters must be a JSON object. Use numbers for numeric filters when appropriate.

Language label: {case.get("language")}
Query type label: {case.get("query_type")}
Dataset id: {case.get("dataset_id")}
Schema columns: {json.dumps(columns, ensure_ascii=False)}
Preview rows: {json.dumps(preview, ensure_ascii=False)}
Conversation turns: {json.dumps(turns, ensure_ascii=False)}
User request: {case.get("query")}
"""


def call_ollama(model: str, prompt: str, timeout: int, ollama_url: str) -> tuple[str, float]:
    started = time.time()
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("response", ""), time.time() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=REPO_DIR / "data/paper13_benchmark_eval.jsonl")
    parser.add_argument("--output", type=Path, default=REPO_DIR / "results/paper13_deep_outputs.jsonl")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--case-group", default=None)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cases = load_jsonl(args.benchmark)
    if args.case_group:
        cases = [case for case in cases if case["case_group"] == args.case_group]
    cases = sorted(cases, key=lambda r: (r["case_group"], r.get("query_type") or "", r["case_uid"]))
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = existing_keys(args.output)
    total = len(models) * len(cases)
    completed = len(done)
    print(json.dumps({"models": models, "cases": len(cases), "already_done": completed, "target_pairs": total}, indent=2))

    with args.output.open("a", encoding="utf-8") as f:
        for model in models:
            for idx, case in enumerate(cases, 1):
                key = (model, case["case_uid"])
                if key in done:
                    continue
                raw = ""
                parsed = None
                error = None
                elapsed = None
                try:
                    raw, elapsed = call_ollama(model, prompt_for(case), args.timeout, args.ollama_url)
                    parsed = extract_json(raw)
                except Exception as exc:  # noqa: BLE001
                    error = repr(exc)
                record = {
                    "model": model,
                    "case_uid": case["case_uid"],
                    "sample_id": case["sample_id"],
                    "case_group": case["case_group"],
                    "language": case["language"],
                    "query_type": case["query_type"],
                    "answerability": case["answerability"],
                    "chart_family": case["chart_family"],
                    "matched_pair_id": case.get("matched_pair_id"),
                    "elapsed_sec": elapsed,
                    "parsed": parsed,
                    "raw_response": raw,
                    "error": error,
                }
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                f.flush()
                completed += 1
                print(f"[{completed}/{total}] {model} {idx}/{len(cases)} {case['case_uid']} error={bool(error)} parsed={parsed is not None}", flush=True)


if __name__ == "__main__":
    main()
