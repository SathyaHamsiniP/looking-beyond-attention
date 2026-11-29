# Seven-rule benchmark results

This folder contains the results for the seven-rule experiments with Qwen3.5-4B. Earlier three-rule work is kept in [three-operand-experiments](../../three-operand-experiments/results/README.md), so the same results do not appear twice.

| Experiment | Saved results |
|---|---|
| [07 — Operator controls](../experiments/07-seven-rule-operator-controls/README.md) | [48/343 correct; answer-position analysis](seven-rules/qwen3.5-4b/operator-controls/README.md) |
| [08 — Activation patching](../experiments/08-seven-rule-activation-patching/README.md) | [896 interventions and layer effects](seven-rules/qwen3.5-4b/activation-patching/README.md) |
| [09 — Probing](../experiments/09-seven-rule-probing/README.md) | [Original predictions, CSVs and plots](seven-rules/qwen3.5-4b/probing/README.md) |
| [06 — LoRA](../experiments/06-seven-rule-lora/README.md) | [48/343 → 112/343 validation answers correct](seven-rules/qwen3.5-4b/lora/README.md), with original losses, selection and predictions |
| [11 — Evidence sufficiency](../experiments/11-evidence-sufficiency/README.md) | [Exact set scores and rule-level metrics](seven-rules/qwen3.5-4b/evidence-sufficiency/comparison.json) and [plot](seven-rules/qwen3.5-4b/evidence-sufficiency/comparison.png) |
| [12 — Context counterfactuals](../experiments/12-context-counterfactuals/README.md) | [Pair results and shortcut baselines](seven-rules/qwen3.5-4b/context-counterfactuals/comparison.json) and [plot](seven-rules/qwen3.5-4b/context-counterfactuals/comparison.png) |

The full seven-rule probing archive keeps the large frozen features outside GitHub. See the [benchmark overview](../README.md) before comparing scores across experiments.
