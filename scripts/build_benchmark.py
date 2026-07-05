#!/usr/bin/env python3
"""Build benchmark subsets from a local ViNL2Vis-FaithBench-style source tree.

The released repository already includes the benchmark JSONL files used in the
paper. This script is only needed when rebuilding those JSONL files from a
separate source dataset checkout.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_DIR = Path(__file__).resolve().parents[1]
SOURCE_TABLES: Path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_table_profile(dataset_id: str) -> dict[str, Any]:
    path = SOURCE_TABLES / f"{dataset_id}.csv"
    if not path.exists():
        return {"table_exists": False, "columns": [], "preview_rows": []}

    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for idx, row in enumerate(reader):
            if idx >= 2:
                break
            rows.append({k: row[k] for k in list(row)[:10]})
        return {
            "table_exists": True,
            "columns": reader.fieldnames or [],
            "preview_rows": rows,
        }


def add_case(group: str, source_split: str, row: dict[str, Any]) -> dict[str, Any]:
    intent = row.get("intent") or {}
    profile = read_table_profile(row["dataset_id"])
    out = {
        "case_uid": f"{group}::{row['sample_id']}",
        "case_group": group,
        "source_split": source_split,
        "sample_id": row["sample_id"],
        "dataset_id": row["dataset_id"],
        "language": row.get("language"),
        "query_type": row.get("query_type"),
        "answerability": row.get("answerability"),
        "query": row.get("query"),
        "turns": row.get("turns") or [],
        "chart_family": row.get("chart_family"),
        "matched_pair_id": row.get("matched_pair_id"),
        "schema_diversity_score": row.get("schema_diversity_score"),
        "gold_intent": intent,
        "gold_chart_types": intent.get("chart_type") or [],
        "gold_x": intent.get("x"),
        "gold_y": intent.get("y"),
        "gold_color": intent.get("color"),
        "gold_filters": intent.get("filters") or {},
        "gold_aggregation": intent.get("aggregation"),
        "gold_sort": intent.get("sort"),
        "candidate_fields": intent.get("candidate_fields") or [],
        "gold_specs": row.get("gold_specs") or [],
        "accepted_alternatives": row.get("accepted_alternatives") or [],
    }
    out.update(profile)
    return out


def stratified_take(rows: list[dict[str, Any]], n: int, key: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        buckets[str(row.get(key))].append(row)
    labels = sorted(buckets)
    base = n // len(labels)
    extra = n % len(labels)
    selected = []
    for idx, label in enumerate(labels):
        take = base + (1 if idx < extra else 0)
        selected.extend(buckets[label][:take])
    return selected[:n]


def matched_pairs_take(rows: list[dict[str, Any]], n_pairs: int) -> list[dict[str, Any]]:
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("matched_pair_id"):
            pairs[row["matched_pair_id"]].append(row)
    selected = []
    for pair_id in sorted(pairs)[:n_pairs]:
        selected.extend(sorted(pairs[pair_id], key=lambda r: r.get("language") or ""))
    return selected


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "total_cases": len(rows),
        "by_group": Counter(row["case_group"] for row in rows),
        "by_language": Counter(row["language"] for row in rows),
        "by_query_type": Counter(row["query_type"] for row in rows),
        "by_answerability": Counter(row["answerability"] for row in rows),
        "by_chart_family": Counter(row["chart_family"] for row in rows),
    }
    return json.loads(json.dumps(summary))


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["case_group", "language", "query_type", "answerability", "chart_family", "count"]
    counts = Counter(
        (
            row["case_group"],
            row["language"],
            row["query_type"],
            row["answerability"],
            row["chart_family"],
        )
        for row in rows
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key, count in sorted(counts.items()):
            writer.writerow(dict(zip(fields[:-1], key)) | {"count": count})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-size", choices=["small", "deep"], default="deep")
    parser.add_argument(
        "--faithbench-dir",
        type=Path,
        required=True,
        help="Path to a ViNL2Vis-FaithBench-style source directory containing data/splits and data/source_tables.",
    )
    args = parser.parse_args()

    faithbench = args.faithbench_dir
    splits = faithbench / "data/splits"
    global SOURCE_TABLES
    SOURCE_TABLES = faithbench / "data/source_tables"

    if not splits.exists() or not SOURCE_TABLES.exists():
        raise SystemExit("Expected --faithbench-dir to contain data/splits and data/source_tables.")

    balanced = load_jsonl(splits / "balanced_eval_1000.jsonl")
    matched = load_jsonl(splits / "matched_bilingual_explicit_1000.jsonl")
    all_samples = load_jsonl(splits / "all_samples.jsonl")
    curated = load_jsonl(splits / "curated_evaluable_samples.jsonl")
    schema = load_jsonl(splits / "schema_diversity_stress_300_v1.jsonl")
    heldout = load_jsonl(splits / "heldout_860_v1.jsonl")

    full_specs = [
        ("vi_balanced", "balanced_eval_1000.jsonl", balanced),
        ("matched_bilingual", "matched_bilingual_explicit_1000.jsonl", matched),
        ("vi_no_diacritics", "all_samples.jsonl", [r for r in all_samples if r.get("language") == "vi_no_diacritics"]),
        ("code_switch", "curated_evaluable_samples.jsonl", [r for r in curated if r.get("language") == "vi_en_mixed"]),
        ("schema_stress", "schema_diversity_stress_300_v1.jsonl", schema),
        ("heldout", "heldout_860_v1.jsonl", heldout),
    ]

    full_rows: list[dict[str, Any]] = []
    for group, split, rows in full_specs:
        full_rows.extend(add_case(group, split, row) for row in rows)

    if args.eval_size == "small":
        eval_parts = [
            ("vi_balanced", "balanced_eval_1000.jsonl", stratified_take(balanced, 75, "query_type")),
            ("matched_bilingual", "matched_bilingual_explicit_1000.jsonl", matched_pairs_take(matched, 25)),
            ("vi_no_diacritics", "all_samples.jsonl", stratified_take([r for r in all_samples if r.get("language") == "vi_no_diacritics"], 30, "query_type")),
            ("code_switch", "curated_evaluable_samples.jsonl", stratified_take([r for r in curated if r.get("language") == "vi_en_mixed"], 30, "query_type")),
            ("schema_stress", "schema_diversity_stress_300_v1.jsonl", stratified_take(schema, 45, "query_type")),
            ("heldout", "heldout_860_v1.jsonl", stratified_take(heldout, 45, "query_type")),
        ]
    else:
        eval_parts = [
            ("vi_balanced", "balanced_eval_1000.jsonl", stratified_take(balanced, 250, "query_type")),
            ("matched_bilingual", "matched_bilingual_explicit_1000.jsonl", matched_pairs_take(matched, 100)),
            ("vi_no_diacritics", "all_samples.jsonl", stratified_take([r for r in all_samples if r.get("language") == "vi_no_diacritics"], 100, "query_type")),
            ("code_switch", "curated_evaluable_samples.jsonl", stratified_take([r for r in curated if r.get("language") == "vi_en_mixed"], 100, "query_type")),
            ("schema_stress", "schema_diversity_stress_300_v1.jsonl", stratified_take(schema, 150, "query_type")),
            ("heldout", "heldout_860_v1.jsonl", stratified_take(heldout, 120, "query_type")),
        ]

    eval_rows: list[dict[str, Any]] = []
    for group, split, rows in eval_parts:
        eval_rows.extend(add_case(group, split, row) for row in rows)

    smoke_parts = [
        ("vi_balanced", "balanced_eval_1000.jsonl", stratified_take(balanced, 25, "query_type")),
        ("matched_bilingual", "matched_bilingual_explicit_1000.jsonl", matched_pairs_take(matched, 8)),
        ("vi_no_diacritics", "all_samples.jsonl", stratified_take([r for r in all_samples if r.get("language") == "vi_no_diacritics"], 10, "query_type")),
        ("code_switch", "curated_evaluable_samples.jsonl", stratified_take([r for r in curated if r.get("language") == "vi_en_mixed"], 10, "query_type")),
        ("schema_stress", "schema_diversity_stress_300_v1.jsonl", stratified_take(schema, 15, "query_type")),
        ("heldout", "heldout_860_v1.jsonl", stratified_take(heldout, 15, "query_type")),
    ]
    smoke_rows: list[dict[str, Any]] = []
    for group, split, rows in smoke_parts:
        smoke_rows.extend(add_case(group, split, row) for row in rows)

    data_dir = REPO_DIR / "data"
    results_dir = REPO_DIR / "results"
    write_jsonl(data_dir / "paper13_benchmark_full.jsonl", full_rows)
    write_jsonl(data_dir / "paper13_benchmark_eval.jsonl", eval_rows)
    write_jsonl(data_dir / "paper13_benchmark_smoke.jsonl", smoke_rows)
    (results_dir / "paper13_benchmark_summary.json").write_text(
        json.dumps({"full": summarize(full_rows), "eval": summarize(eval_rows), "smoke": summarize(smoke_rows)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_summary_csv(results_dir / "paper13_benchmark_eval_breakdown.csv", eval_rows)

    print(json.dumps({"full_cases": len(full_rows), "eval_cases": len(eval_rows), "smoke_cases": len(smoke_rows)}, indent=2))


if __name__ == "__main__":
    main()
