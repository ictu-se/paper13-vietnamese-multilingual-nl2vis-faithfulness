#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REPO_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_DIR / "results"
TABLES_DIR = REPO_DIR / "tables"
FIGURES_DIR = REPO_DIR / "figures"
NOTES_DIR = REPO_DIR / "notes"


MODEL_ORDER = [
    "gemma3:4b",
    "qwen2.5-coder:7b",
    "mistral:7b",
    "llama3.2:3b",
    "deepseek-coder:6.7b",
    "phi3:mini",
    "qwen2.5:3b",
]

DISPLAY_MODEL = {
    "gemma3:4b": "Gemma3 4B",
    "qwen2.5-coder:7b": "Qwen2.5-Coder 7B",
    "mistral:7b": "Mistral 7B",
    "llama3.2:3b": "Llama3.2 3B",
    "deepseek-coder:6.7b": "DeepSeek-Coder 6.7B",
    "phi3:mini": "Phi3 Mini",
    "qwen2.5:3b": "Qwen2.5 3B",
}


def ensure_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    return df.sort_values("model")


def percent_table(df: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
    out = df[keep].copy()
    metric_cols = [c for c in out.columns if c not in {"model", "language", "query_type", "error_type", "count", "matched_pairs"}]
    for col in metric_cols:
        out[col] = (out[col] * 100).round(1)
    if "model" in out:
        out["model"] = out["model"].map(DISPLAY_MODEL).fillna(out["model"].astype(str))
    return out


def write_tables(summary: pd.DataFrame, by_lang: pd.DataFrame, by_query: pd.DataFrame, errors: pd.DataFrame, pairs: pd.DataFrame) -> None:
    summary_cols = [
        "model",
        "json_valid",
        "answerability_correct",
        "over_refusal",
        "false_plot",
        "chart_match",
        "x_match",
        "y_match",
        "aggregation_match",
        "core_intent_match",
    ]
    percent_table(ordered(summary), summary_cols).to_csv(TABLES_DIR / "table_01_model_summary_percent.csv", index=False)

    lang = by_lang.pivot(index="model", columns="language", values="core_intent_match").reindex(MODEL_ORDER)
    lang = (lang * 100).round(1).reset_index()
    lang["model"] = lang["model"].map(DISPLAY_MODEL)
    lang.to_csv(TABLES_DIR / "table_02_language_core_intent_percent.csv", index=False)

    query = by_query.pivot(index="model", columns="query_type", values="core_intent_match").reindex(MODEL_ORDER)
    query = (query * 100).round(1).reset_index()
    query["model"] = query["model"].map(DISPLAY_MODEL)
    query.to_csv(TABLES_DIR / "table_03_query_type_core_intent_percent.csv", index=False)

    err = errors.copy()
    err["model"] = pd.Categorical(err["model"], categories=MODEL_ORDER, ordered=True)
    err = err.sort_values(["model", "error_type"])
    err["model"] = err["model"].map(DISPLAY_MODEL)
    err.to_csv(TABLES_DIR / "table_04_error_taxonomy_counts.csv", index=False)

    pair_out = pairs.copy()
    pair_out["model"] = pd.Categorical(pair_out["model"], categories=MODEL_ORDER, ordered=True)
    pair_out = pair_out.sort_values("model")
    pair_out["core_consistency"] = (pair_out["core_consistency"] * 100).round(1)
    pair_out["model"] = pair_out["model"].map(DISPLAY_MODEL)
    pair_out.to_csv(TABLES_DIR / "table_05_matched_pair_consistency_percent.csv", index=False)


def save_fig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()


def make_figures(summary: pd.DataFrame, by_lang: pd.DataFrame, errors: pd.DataFrame) -> None:
    colors = {
        "Gemma3 4B": "#3b82f6",
        "Qwen2.5-Coder 7B": "#0f766e",
        "Mistral 7B": "#f59e0b",
        "Llama3.2 3B": "#64748b",
        "DeepSeek-Coder 6.7B": "#7c3aed",
        "Phi3 Mini": "#ef4444",
        "Qwen2.5 3B": "#111827",
    }

    s = ordered(summary)
    labels = [DISPLAY_MODEL[m] for m in s["model"].astype(str)]
    vals = s["core_intent_match"] * 100
    plt.figure(figsize=(8.8, 4.8))
    plt.bar(labels, vals, color=[colors[l] for l in labels])
    plt.ylabel("Core intent match (%)")
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0, 100)
    plt.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    save_fig(FIGURES_DIR / "fig_01_core_intent_by_model")

    plt.figure(figsize=(6.2, 5.0))
    plt.scatter(s["answerability_correct"] * 100, s["core_intent_match"] * 100, s=72, color=[colors[l] for l in labels])
    for _, row in s.iterrows():
        label = DISPLAY_MODEL[str(row["model"])]
        plt.annotate(label, (row["answerability_correct"] * 100, row["core_intent_match"] * 100), xytext=(5, 4), textcoords="offset points", fontsize=8)
    plt.xlabel("Answerability accuracy (%)")
    plt.ylabel("Core intent match (%)")
    plt.xlim(0, 105)
    plt.ylim(0, 80)
    plt.grid(color="#e5e7eb", linewidth=0.8)
    save_fig(FIGURES_DIR / "fig_02_answerability_vs_grounding")

    heat = by_lang.pivot(index="model", columns="language", values="core_intent_match").reindex(MODEL_ORDER)
    heat = heat[["en", "vi", "vi_en_mixed", "vi_no_diacritics"]] * 100
    plt.figure(figsize=(7.8, 4.9))
    im = plt.imshow(heat.values, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    plt.colorbar(im, label="Core intent match (%)")
    plt.xticks(range(len(heat.columns)), ["English", "Vietnamese", "Code-switch", "No diacritics"], rotation=20, ha="right")
    plt.yticks(range(len(heat.index)), [DISPLAY_MODEL[str(m)] for m in heat.index])
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            plt.text(j, i, f"{heat.iloc[i, j]:.0f}", ha="center", va="center", color="white" if heat.iloc[i, j] < 55 else "black", fontsize=8)
    save_fig(FIGURES_DIR / "fig_03_language_core_intent_heatmap")

    err = errors.pivot(index="model", columns="error_type", values="count").fillna(0).reindex(MODEL_ORDER)
    err = err[["invalid_json", "over_refusal_answerable", "false_plot_unanswerable", "chart_mismatch", "field_mismatch"]]
    plt.figure(figsize=(9.2, 5.0))
    bottom = None
    stack_colors = ["#9ca3af", "#ef4444", "#f97316", "#3b82f6", "#0f766e"]
    for color, col in zip(stack_colors, err.columns):
        vals = err[col].values
        plt.bar([DISPLAY_MODEL[str(m)] for m in err.index], vals, bottom=bottom, label=col.replace("_", " "), color=color)
        bottom = vals if bottom is None else bottom + vals
    plt.ylabel("Error count")
    plt.xticks(rotation=30, ha="right")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    save_fig(FIGURES_DIR / "fig_04_error_taxonomy_stacked")


def write_notes(summary: pd.DataFrame, by_lang: pd.DataFrame, by_query: pd.DataFrame, pairs: pd.DataFrame) -> None:
    best = summary.sort_values("core_intent_match", ascending=False).iloc[0]
    mistral = summary.loc[summary["model"] == "mistral:7b"].iloc[0]
    qcoder = summary.loc[summary["model"] == "qwen2.5-coder:7b"].iloc[0]
    llama = summary.loc[summary["model"] == "llama3.2:3b"].iloc[0]
    qsmall = summary.loc[summary["model"] == "qwen2.5:3b"].iloc[0]
    deepseek = summary.loc[summary["model"] == "deepseek-coder:6.7b"].iloc[0]
    gemma_lang = by_lang.loc[by_lang["model"] == "gemma3:4b"].set_index("language")
    qcoder_lang = by_lang.loc[by_lang["model"] == "qwen2.5-coder:7b"].set_index("language")
    mistral_query = by_query.loc[by_query["model"] == "mistral:7b"].set_index("query_type")
    qcoder_query = by_query.loc[by_query["model"] == "qwen2.5-coder:7b"].set_index("query_type")
    pair_map = pairs.set_index("model")["core_consistency"]

    note = {
        "benchmark": {
            "eval_cases": 920,
            "model_outputs": 6440,
            "models": MODEL_ORDER,
            "stress_groups": ["vi_balanced", "matched_bilingual", "vi_no_diacritics", "code_switch", "schema_stress", "heldout"],
        },
        "main_findings": [
            f"{DISPLAY_MODEL[best['model']]} is the strongest overall baseline with {best['core_intent_match']:.3f} core-intent match, {best['answerability_correct']:.3f} answerability accuracy, and perfect JSON validity.",
            f"Mistral 7B has high chart and aggregation matching ({mistral['chart_match']:.3f}, {mistral['aggregation_match']:.3f}) but lower field grounding, producing {mistral['core_intent_match']:.3f} core-intent match.",
            f"Qwen2.5-Coder 7B is more balanced for intent grounding than the small general Qwen model ({qcoder['core_intent_match']:.3f} vs {qsmall['core_intent_match']:.3f}), but still over-refuses {qcoder['over_refusal']:.3f} of answerable cases.",
            f"Llama3.2 3B separates answerability from grounding: answerability is {llama['answerability_correct']:.3f}, but core-intent match is only {llama['core_intent_match']:.3f}.",
            f"DeepSeek-Coder 6.7B and Qwen2.5 3B are dominated by over-refusal ({deepseek['over_refusal']:.3f} and {qsmall['over_refusal']:.3f}), despite mostly valid JSON.",
            f"Gemma3 4B is robust on code-switching ({gemma_lang.loc['vi_en_mixed', 'core_intent_match']:.3f}) but drops on no-diacritics ({gemma_lang.loc['vi_no_diacritics', 'core_intent_match']:.3f}); Qwen2.5-Coder drops more sharply on no-diacritics ({qcoder_lang.loc['vi_no_diacritics', 'core_intent_match']:.3f}).",
            f"Underspecified and multi-turn queries are handled best by Qwen2.5-Coder and Gemma; Mistral is strong on underspecified ({mistral_query.loc['underspecified', 'core_intent_match']:.3f}) but weaker on multi-turn ({mistral_query.loc['multi_turn', 'core_intent_match']:.3f}).",
            "Matched-pair consistency should be interpreted together with accuracy: weak models can be consistent by refusing or repeating the same wrong decision.",
        ],
        "matched_pair_consistency": {DISPLAY_MODEL[m]: round(float(pair_map[m]), 3) for m in MODEL_ORDER},
        "recommended_tables": [
            "tables/table_01_model_summary_percent.csv",
            "tables/table_02_language_core_intent_percent.csv",
            "tables/table_03_query_type_core_intent_percent.csv",
            "tables/table_04_error_taxonomy_counts.csv",
            "tables/table_05_matched_pair_consistency_percent.csv",
        ],
        "recommended_figures": [
            "figures/fig_01_core_intent_by_model.png",
            "figures/fig_02_answerability_vs_grounding.png",
            "figures/fig_03_language_core_intent_heatmap.png",
            "figures/fig_04_error_taxonomy_stacked.png",
        ],
    }
    (NOTES_DIR / "deep_experiment_insights.json").write_text(json.dumps(note, indent=2), encoding="utf-8")

    lines = [
        "# Deep Experiment Insights - Vietnamese Multilingual NL2Vis Faithfulness",
        "",
        "## Final run",
        "",
        "- Benchmark: 920 evaluation cases.",
        "- Outputs: 6,440 model-case outputs from 7 local Ollama model families.",
        "- Evaluation axes: JSON validity, answerability, false plot, over-refusal, chart type, x/y grounding, color/filter/aggregation/sort, and strict core-intent match.",
        "",
        "## Main findings",
        "",
    ]
    lines.extend(f"- {item}" for item in note["main_findings"])
    lines.extend([
        "",
        "## Artifact map",
        "",
        "- Tables are in `../tables/`.",
        "- Figures are in `../figures/` as both PNG and PDF.",
        "- Raw outputs and scored cases remain in `../results/`.",
        "",
    ])
    (NOTES_DIR / "deep_experiment_insights.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    summary = pd.read_csv(RESULTS_DIR / "nl2vis_deep_model_summary.csv")
    by_lang = pd.read_csv(RESULTS_DIR / "nl2vis_deep_by_language.csv")
    by_query = pd.read_csv(RESULTS_DIR / "nl2vis_deep_by_query_type.csv")
    errors = pd.read_csv(RESULTS_DIR / "nl2vis_deep_error_taxonomy.csv")
    pairs = pd.read_csv(RESULTS_DIR / "nl2vis_deep_matched_pair_consistency.csv")
    write_tables(summary, by_lang, by_query, errors, pairs)
    make_figures(summary, by_lang, errors)
    write_notes(summary, by_lang, by_query, pairs)
    print(json.dumps({
        "tables": len(list(TABLES_DIR.glob("table_*.csv"))),
        "figure_files": len(list(FIGURES_DIR.glob("fig_*.png"))) + len(list(FIGURES_DIR.glob("fig_*.pdf"))),
        "notes": [
            "notes/deep_experiment_insights.md",
            "notes/deep_experiment_insights.json",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
