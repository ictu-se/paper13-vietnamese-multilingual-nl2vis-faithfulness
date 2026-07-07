#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"
TABLES_DIR = PAPER_DIR / "tables"
FIGURES_DIR = PAPER_DIR / "figures"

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


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * cdf)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, reps: int = 3000) -> tuple[float, float]:
    n = len(values)
    draws = rng.integers(0, n, size=(reps, n))
    means = values[draws].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def save_fig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()


def confidence_and_tests(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(20260707)
    rows = []
    best = "gemma3:4b"
    best_df = df[df["model"] == best].set_index("case_uid").sort_index()
    best_core = best_df["core_intent_match"].astype(bool)
    for model in MODEL_ORDER:
        cur = df[df["model"] == model].set_index("case_uid").sort_index()
        vals = cur["core_intent_match"].astype(float).to_numpy()
        lo, hi = bootstrap_ci(vals, rng)
        if model == best:
            diff = 0.0
            diff_lo = 0.0
            diff_hi = 0.0
            p = 1.0
            b = c = 0
        else:
            aligned = cur.loc[best_df.index, "core_intent_match"].astype(bool)
            b = int((best_core & ~aligned).sum())
            c = int((~best_core & aligned).sum())
            p = mcnemar_exact_p(b, c)
            diff_vals = best_core.astype(float).to_numpy() - aligned.astype(float).to_numpy()
            diff = float(diff_vals.mean())
            dlo, dhi = bootstrap_ci(diff_vals, rng)
            diff_lo, diff_hi = float(dlo), float(dhi)
        rows.append(
            {
                "model": DISPLAY_MODEL[model],
                "core_percent": vals.mean() * 100,
                "ci_low": lo * 100,
                "ci_high": hi * 100,
                "gap_vs_gemma": diff * 100,
                "gap_ci_low": diff_lo * 100,
                "gap_ci_high": diff_hi * 100,
                "mcnemar_b": b,
                "mcnemar_c": c,
                "mcnemar_p": p,
            }
        )
    out = pd.DataFrame(rows)
    for col in ["core_percent", "ci_low", "ci_high", "gap_vs_gemma", "gap_ci_low", "gap_ci_high"]:
        out[col] = out[col].round(1)
    out["mcnemar_p"] = out["mcnemar_p"].map(lambda x: "<0.0001" if x < 0.0001 else f"{x:.4f}")
    return out


def stress_gaps(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        m = df[df["model"] == model]
        vi = m[m["language"] == "vi"]["core_intent_match"].mean()
        no_diac = m[m["language"] == "vi_no_diacritics"]["core_intent_match"].mean()
        code = m[m["language"] == "vi_en_mixed"]["core_intent_match"].mean()
        en = m[m["language"] == "en"]["core_intent_match"].mean()
        vi_bal = m[m["case_group"] == "vi_balanced"]["core_intent_match"].mean()
        schema = m[m["case_group"] == "schema_stress"]["core_intent_match"].mean()
        matched = m[m["case_group"] == "matched_bilingual"]["core_intent_match"].mean()
        heldout = m[m["case_group"] == "heldout"]["core_intent_match"].mean()
        rows.append(
            {
                "model": DISPLAY_MODEL[model],
                "vi_core": vi * 100,
                "no_diacritics_core": no_diac * 100,
                "no_diacritics_drop": (vi - no_diac) * 100,
                "code_switch_delta": (code - vi) * 100,
                "english_delta": (en - vi) * 100,
                "schema_stress_drop": (vi_bal - schema) * 100,
                "matched_bilingual_drop": (vi_bal - matched) * 100,
                "heldout_delta": (heldout - vi_bal) * 100,
            }
        )
    out = pd.DataFrame(rows)
    for col in out.columns:
        if col != "model":
            out[col] = out[col].round(1)
    return out


def repair_upper_bound(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        m = df[df["model"] == model].copy()
        current = m["core_intent_match"].mean()
        field_repairable = (
            m["json_valid"].astype(bool)
            & m["answerability_correct"].astype(bool)
            & m["chart_match"].astype(bool)
            & m["color_match"].astype(bool)
            & m["filter_match"].astype(bool)
            & m["aggregation_match"].astype(bool)
            & m["sort_match"].astype(bool)
        )
        field_upper = (m["core_intent_match"].astype(bool) | field_repairable).mean()
        decision_repairable = (
            m["json_valid"].astype(bool)
            & m["chart_match"].astype(bool)
            & m["x_match"].astype(bool)
            & m["y_match"].astype(bool)
            & m["color_match"].astype(bool)
            & m["filter_match"].astype(bool)
            & m["aggregation_match"].astype(bool)
            & m["sort_match"].astype(bool)
        )
        decision_upper = (m["core_intent_match"].astype(bool) | decision_repairable).mean()
        combined_repairable = (
            m["json_valid"].astype(bool)
            & m["chart_match"].astype(bool)
            & m["color_match"].astype(bool)
            & m["filter_match"].astype(bool)
            & m["aggregation_match"].astype(bool)
            & m["sort_match"].astype(bool)
        )
        combined_upper = (m["core_intent_match"].astype(bool) | combined_repairable).mean()
        rows.append(
            {
                "model": DISPLAY_MODEL[model],
                "current_core": current * 100,
                "field_repair_upper": field_upper * 100,
                "field_gain": (field_upper - current) * 100,
                "answerability_repair_upper": decision_upper * 100,
                "answerability_gain": (decision_upper - current) * 100,
                "combined_upper": combined_upper * 100,
                "combined_gain": (combined_upper - current) * 100,
            }
        )
    out = pd.DataFrame(rows)
    for col in out.columns:
        if col != "model":
            out[col] = out[col].round(1)
    return out


def make_figures(ci: pd.DataFrame, stress: pd.DataFrame, repair: pd.DataFrame) -> None:
    labels = ci["model"].tolist()
    y = np.arange(len(labels))
    plt.figure(figsize=(8.2, 4.8))
    plt.errorbar(
        ci["core_percent"],
        y,
        xerr=[ci["core_percent"] - ci["ci_low"], ci["ci_high"] - ci["core_percent"]],
        fmt="o",
        color="#2563eb",
        ecolor="#93c5fd",
        capsize=3,
    )
    plt.yticks(y, labels)
    plt.xlabel("Core-intent match with 95% bootstrap CI (%)")
    plt.xlim(0, 85)
    plt.grid(axis="x", color="#e5e7eb")
    save_fig(FIGURES_DIR / "fig_05_core_intent_confidence")

    plt.figure(figsize=(8.4, 4.8))
    width = 0.35
    x = np.arange(len(labels))
    plt.bar(x - width / 2, stress["no_diacritics_drop"], width, label="No-diacritics drop", color="#dc2626")
    plt.bar(x + width / 2, stress["schema_stress_drop"], width, label="Schema-stress drop", color="#7c3aed")
    plt.axhline(0, color="#111827", linewidth=0.8)
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("Drop from reference slice (percentage points)")
    plt.legend(fontsize=8)
    plt.grid(axis="y", color="#e5e7eb")
    save_fig(FIGURES_DIR / "fig_06_stress_condition_gaps")

    plt.figure(figsize=(8.4, 4.8))
    plt.bar(labels, repair["current_core"], label="Current", color="#64748b")
    plt.bar(labels, repair["field_gain"], bottom=repair["current_core"], label="Field-repair upper-bound gain", color="#0f766e")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Core-intent match or upper bound (%)")
    plt.ylim(0, 100)
    plt.legend(fontsize=8)
    plt.grid(axis="y", color="#e5e7eb")
    save_fig(FIGURES_DIR / "fig_07_field_repair_upper_bound")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS_DIR / "nl2vis_deep_scored_cases.csv")
    ci = confidence_and_tests(df)
    stress = stress_gaps(df)
    repair = repair_upper_bound(df)
    ci.to_csv(TABLES_DIR / "table_06_core_intent_confidence_tests.csv", index=False)
    stress.to_csv(TABLES_DIR / "table_07_stress_condition_gaps.csv", index=False)
    repair.to_csv(TABLES_DIR / "table_08_repair_upper_bounds.csv", index=False)
    make_figures(ci, stress, repair)
    print("wrote", TABLES_DIR / "table_06_core_intent_confidence_tests.csv")
    print("wrote", TABLES_DIR / "table_07_stress_condition_gaps.csv")
    print("wrote", TABLES_DIR / "table_08_repair_upper_bounds.csv")


if __name__ == "__main__":
    main()
