# Deep Experiment Insights - Vietnamese Multilingual NL2Vis Faithfulness

## Final run

- Benchmark: 920 evaluation cases.
- Outputs: 6,440 model-case outputs from 7 local Ollama model families.
- Evaluation axes: JSON validity, answerability, false plot, over-refusal, chart type, x/y grounding, color/filter/aggregation/sort, and strict core-intent match.

## Main findings

- Gemma3 4B is the strongest overall baseline with 0.727 core-intent match, 0.972 answerability accuracy, and perfect JSON validity.
- Mistral 7B has high chart and aggregation matching (0.777, 0.799) but lower field grounding, producing 0.527 core-intent match.
- Qwen2.5-Coder 7B is more balanced for intent grounding than the small general Qwen model (0.597 vs 0.122), but still over-refuses 0.190 of answerable cases.
- Llama3.2 3B separates answerability from grounding: answerability is 0.937, but core-intent match is only 0.112.
- DeepSeek-Coder 6.7B and Qwen2.5 3B are dominated by over-refusal (0.735 and 0.756), despite mostly valid JSON.
- Gemma3 4B is robust on code-switching (1.000) but drops on no-diacritics (0.610); Qwen2.5-Coder drops more sharply on no-diacritics (0.140).
- Underspecified and multi-turn queries are handled best by Qwen2.5-Coder and Gemma; Mistral is strong on underspecified (0.946) but weaker on multi-turn (0.216).
- Matched-pair consistency should be interpreted together with accuracy: weak models can be consistent by refusing or repeating the same wrong decision.

## Artifact map

- Tables are in `../tables/`.
- Figures are in `../figures/` as both PNG and PDF.
- Raw outputs and scored cases remain in `../results/`.
