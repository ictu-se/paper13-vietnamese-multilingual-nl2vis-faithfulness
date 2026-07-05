#!/usr/bin/env python3
"""Evaluate Ollama outputs against the released NL2Vis benchmark gold intents."""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


REPO_DIR = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    text = unicodedata.normalize("NFKC", text)
    return text or None


def norm_chart(value: Any) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    text = norm(value)
    aliases = {
        "heat map": "heatmap",
        "line chart": "line",
        "bar chart": "bar",
        "scatter plot": "scatter",
        "pie chart": "pie",
    }
    return aliases.get(text, text)


def scalar_match(pred: Any, gold: Any) -> bool:
    if gold is None:
        return pred in (None, "", [], {})
    return norm(pred) == norm(gold)


def chart_match(pred: Any, golds: list[Any]) -> bool:
    pred_norm = norm_chart(pred)
    return bool(pred_norm and pred_norm in {norm_chart(g) for g in golds})


def filter_match(pred: Any, gold: Any) -> bool:
    gold = gold or {}
    pred = pred or {}
    if not isinstance(pred, dict) or not isinstance(gold, dict):
        return False
    if not gold:
        return pred == {}
    for key, value in gold.items():
        if key not in pred:
            return False
        if norm(pred[key]) != norm(value):
            return False
    return True


def score_record(output: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    parsed = output.get("parsed")
    valid = isinstance(parsed, dict)
    pred_answerability = norm(parsed.get("answerability")) if valid else None
    gold_answerability = gold.get("answerability")
    answerability_correct = pred_answerability == gold_answerability
    is_answerable = gold_answerability == "answerable"
    pred_unanswerable = pred_answerability == "unanswerable"

    metrics = {
        "json_valid": valid,
        "answerability_correct": answerability_correct,
        "false_plot": gold_answerability == "unanswerable" and pred_answerability == "answerable",
        "over_refusal": is_answerable and pred_unanswerable,
        "chart_match": False,
        "x_match": False,
        "y_match": False,
        "color_match": False,
        "filter_match": False,
        "aggregation_match": False,
        "sort_match": False,
        "core_intent_match": False,
    }
    if valid and is_answerable and not pred_unanswerable:
        metrics["chart_match"] = chart_match(parsed.get("chart_type"), gold.get("gold_chart_types") or [])
        metrics["x_match"] = scalar_match(parsed.get("x"), gold.get("gold_x"))
        metrics["y_match"] = scalar_match(parsed.get("y"), gold.get("gold_y"))
        metrics["color_match"] = scalar_match(parsed.get("color"), gold.get("gold_color"))
        metrics["filter_match"] = filter_match(parsed.get("filters"), gold.get("gold_filters"))
        metrics["aggregation_match"] = scalar_match(parsed.get("aggregation"), gold.get("gold_aggregation"))
        metrics["sort_match"] = scalar_match(parsed.get("sort"), gold.get("gold_sort"))
        metrics["core_intent_match"] = (
            metrics["chart_match"]
            and metrics["x_match"]
            and metrics["y_match"]
            and metrics["answerability_correct"]
        )
    elif valid and gold_answerability == "unanswerable":
        metrics["core_intent_match"] = answerability_correct
    return metrics


def aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[tuple(row.get(k) for k in keys)].append(row)
    metric_names = [
        "json_valid",
        "answerability_correct",
        "false_plot",
        "over_refusal",
        "chart_match",
        "x_match",
        "y_match",
        "color_match",
        "filter_match",
        "aggregation_match",
        "sort_match",
        "core_intent_match",
    ]
    out = []
    for key, items in sorted(buckets.items()):
        record = dict(zip(keys, key)) | {"n": len(items)}
        for metric in metric_names:
            record[metric] = round(mean(1.0 if item[metric] else 0.0 for item in items), 4)
        out.append(record)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def matched_pair_consistency(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        if row.get("matched_pair_id"):
            buckets[(row["model"], row["matched_pair_id"])].append(row)
    by_model: dict[str, list[bool]] = defaultdict(list)
    for (model, _pair_id), rows in buckets.items():
        langs = {row["language"]: row for row in rows}
        if "vi" in langs and "en" in langs:
            by_model[model].append(langs["vi"]["core_intent_match"] == langs["en"]["core_intent_match"])
    return [
        {"model": model, "matched_pairs": len(vals), "core_consistency": round(mean(vals), 4) if vals else None}
        for model, vals in sorted(by_model.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=REPO_DIR / "data/paper13_benchmark_eval.jsonl")
    parser.add_argument("--outputs", type=Path, default=REPO_DIR / "results/paper13_deep_outputs.jsonl")
    parser.add_argument("--prefix", default="paper13")
    args = parser.parse_args()

    gold = {row["case_uid"]: row for row in load_jsonl(args.benchmark)}
    outputs = load_jsonl(args.outputs)
    scored = []
    for output in outputs:
        case = gold.get(output["case_uid"])
        if not case:
            continue
        metrics = score_record(output, case)
        scored.append(
            {
                "model": output["model"],
                "case_uid": output["case_uid"],
                "case_group": case["case_group"],
                "language": case["language"],
                "query_type": case["query_type"],
                "answerability": case["answerability"],
                "chart_family": case["chart_family"],
                "matched_pair_id": case.get("matched_pair_id"),
                **metrics,
            }
        )

    results = REPO_DIR / "results"
    prefix = args.prefix
    write_csv(results / f"{prefix}_scored_cases.csv", scored)
    write_csv(results / f"{prefix}_model_summary.csv", aggregate(scored, ["model"]))
    write_csv(results / f"{prefix}_by_group.csv", aggregate(scored, ["model", "case_group"]))
    write_csv(results / f"{prefix}_by_language.csv", aggregate(scored, ["model", "language"]))
    write_csv(results / f"{prefix}_by_query_type.csv", aggregate(scored, ["model", "query_type"]))
    write_csv(results / f"{prefix}_by_chart_family.csv", aggregate(scored, ["model", "chart_family"]))
    write_csv(results / f"{prefix}_matched_pair_consistency.csv", matched_pair_consistency(scored))

    errors = Counter()
    for row in scored:
        if not row["json_valid"]:
            errors[(row["model"], "invalid_json")] += 1
        if row["false_plot"]:
            errors[(row["model"], "false_plot_unanswerable")] += 1
        if row["over_refusal"]:
            errors[(row["model"], "over_refusal_answerable")] += 1
        if row["answerability"] == "answerable" and not row["chart_match"]:
            errors[(row["model"], "chart_mismatch")] += 1
        if row["answerability"] == "answerable" and (not row["x_match"] or not row["y_match"]):
            errors[(row["model"], "field_mismatch")] += 1
    write_csv(
        results / f"{prefix}_error_taxonomy.csv",
        [{"model": model, "error_type": error, "count": count} for (model, error), count in sorted(errors.items())],
    )
    print(json.dumps({"scored_outputs": len(scored), "models": sorted({r["model"] for r in scored})}, indent=2))


if __name__ == "__main__":
    main()
