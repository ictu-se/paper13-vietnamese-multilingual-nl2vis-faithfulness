# Vietnamese and Multilingual NL2Vis Faithfulness

This repository contains the reproducibility artifacts for the paper:

**Vietnamese and Multilingual NL2Vis Faithfulness: A Component-Level Benchmark for Chart Specification Grounding**

The artifact includes benchmark JSONL files, local Ollama model outputs, deterministic scoring scripts, generated result tables, and figures.

## Contents

- `data/`: released benchmark splits used in the paper.
- `results/`: raw final model outputs and deterministic scoring outputs.
- `tables/`: manuscript-ready CSV tables.
- `figures/`: manuscript figures in PNG and PDF.
- `scripts/`: portable scripts for rerunning local models, scoring outputs, and regenerating tables/figures.

## Main Evaluation Split

The main evaluation split contains 920 cases and covers Vietnamese, English, no-diacritics Vietnamese, code-switching, matched bilingual pairs, schema stress, held-out Vietnamese cases, ambiguous requests, underspecified requests, multi-turn requests, and unanswerable requests.

The final run contains 6,440 model-case outputs from seven local Ollama model labels:

- `gemma3:4b`
- `qwen2.5-coder:7b`
- `mistral:7b`
- `llama3.2:3b`
- `deepseek-coder:6.7b`
- `phi3:mini`
- `qwen2.5:3b`

## Reproduce Tables and Figures

Install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Regenerate deterministic scores from the released raw outputs:

```bash
python3 scripts/evaluate_outputs.py \
  --benchmark data/nl2vis_benchmark_eval.jsonl \
  --outputs results/nl2vis_deep_outputs.jsonl \
  --prefix nl2vis_deep
```

Regenerate manuscript tables and figures:

```bash
python3 scripts/generate_artifacts.py
python3 scripts/run_additional_experiments.py
```

The second command regenerates bootstrap confidence intervals, paired tests, stress-gap diagnostics, and deterministic field-repair upper-bound tables and figures.

The released benchmark files are already present. If you have a separate ViNL2Vis-FaithBench-style source checkout and want to rebuild the benchmark JSONL files, run:

```bash
python3 scripts/build_benchmark.py --faithbench-dir /path/to/vinl2vis-faithbench --eval-size deep
```

## Rerun Local Ollama Baselines

Start Ollama locally, install the target models, then run:

```bash
python3 scripts/run_ollama.py \
  --benchmark data/nl2vis_benchmark_eval.jsonl \
  --output results/nl2vis_deep_outputs_rerun.jsonl \
  --models gemma3:4b,qwen2.5-coder:7b,mistral:7b,llama3.2:3b,deepseek-coder:6.7b,phi3:mini,qwen2.5:3b
```

Use `--max-cases` for a smoke run and `--ollama-url` if Ollama is served at a non-default URL.

## Primary Metrics

The evaluator reports JSON validity, answerability accuracy, false plotting of unanswerable requests, over-refusal of answerable requests, chart match, x/y field match, color/filter/aggregation/sort match, and strict core-intent match.

Strict core-intent match requires correct answerability and, for answerable requests, correct chart type plus core x/y field grounding. For unanswerable requests, it requires the correct non-chart decision.

## Notes

The repository is intended as a paper artifact, not as a production NL2Vis system. The released benchmark records include the schema context needed for the reported evaluation.
