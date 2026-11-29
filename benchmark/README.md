# Looking beyond Qwen's answers

When we ask a vision-language model to find a logical rule from pictures, what does a correct answer really tell us? And if it gives a wrong answer, has it understood nothing at all?

These benchmark experiments explore those questions with **Qwen3.5-4B**. In each question, pictures contain different combinations of a green cube (A), blue sphere (B), and red cylinder (C). All the pictures follow one hidden Boolean rule, and Qwen has to identify it. We first worked with three possible rules, then tried seven.

## Experiments

| Experiment | Question | What we found with seven rules |
|---|---|---|
| [07 — Operator controls](experiments/07-seven-rule-operator-controls/README.md) | Does Qwen actually identify the rule, or favor certain answer positions? | **48/343 correct (14.0%)**, about chance. It picked only the last two options. |
| [08 — Activation patching](experiments/08-seven-rule-activation-patching/README.md) | Can changing what happens inside Qwen change the rule it chooses? | The swaps changed answer probabilities, but not in a way that proves the rules were being used. |
| [09 — Probing](experiments/09-seven-rule-probing/README.md) | Is rule-related information present inside Qwen even when its answer is wrong? | Final-layer probes scored **30.6%, 38.8%, and 20.4%** with one, five, and ten images; Qwen itself scored about 14.3%. |
| [06 — LoRA](experiments/06-seven-rule-lora/README.md) | Would additional training help? | **48/343 → 112/343 correct (13.99% → 32.65%)**, a gain of 18.66 percentage points after 111 updates; epoch 3 was selected. |
| [10 — Patching after LoRA](experiments/10-layer-patching/README.md) | Which layer helped after training, and can it change which rule Qwen chooses? | Validation answers and test pairs checked. Layer measurements pending. |
| [11 — Evidence sufficiency](experiments/11-evidence-sufficiency/README.md) | Can Qwen keep every rule that still fits as evidence arrives? | Visual exact set match was **3/252** for both models. The best symbolic score was **8/252**. |
| [12 — Context counterfactuals](experiments/12-context-counterfactuals/README.md) | Can the same focal image support different answers when the surrounding images change? | Visual LoRA got both answers right on **7/126** context presentations. The annotation-based frequency shortcut solved **9/18** distinct context pairs. |

LoRA improved the validation score and reduced the extreme preference for the last two answer positions. The gains were uneven: R4 and R5 improved most, while R1 and R7 became worse.

Does Qwen associate visual patterns with a rule, or does it use the evidence to update which rules are possible? Experiments 11 and 12 test this directly on fresh scenes.

The experiments are connected, but answer accuracy, probe accuracy, and activation patching test different things. A probe doing well does not mean Qwen reasons correctly; a change after patching does not prove rule information was transferred.

### Reading the results

The strongest lesson so far is that **the model's answer does not tell the whole story**. It has a strong habit of choosing certain answer positions. At the same time, a separately trained probe can sometimes identify the correct rule from information inside the model. Whether that information supports actual logical reasoning remains open.

The five-image probing condition is especially important to interpret carefully: those images were chosen knowing the correct rule. Also, images repeat across some sets, and most of the seven-rule experiments use validation data rather than an untouched final test. Comparing three-rule and seven-rule scores directly would be misleading because the setups differ.

Find the seven-rule CSVs, figures and run records in the [benchmark results folder](results/README.md). Start with the [three-rule experiment index](../three-operand-experiments/README.md) for the earlier work. The newer benchmark code is in this `benchmark/` directory. The CPU test command is below.

Large image sets and model checkpoints are not included in the repository. The full seven-rule probing ZIP retains the frozen feature arrays and their metadata; only compact results belong in Git.

## Code and checks

The scripts were reorganized under [code/](code/README.md), with common utilities in `code/00-common/`, seven-rule experiments in numbered folders, and CPU tests in [tests/](tests/README.md). Reorganizing the files changed source-code hashes: **to reproduce or resume a saved pre-move run, use its [matching original checkout](code/README.md#earlier-saved-runs)** rather than changing the saved configuration.

```bash
python -m unittest discover -s benchmark/tests -p 'test_*.py'
```

## Drive backups

Before importing the Drive helper, set `LBA_DRIVE_EMAIL` to the expected account and `LBA_DRIVE_FOLDER_ID` to the writable destination folder. Set both in your local environment or Colab session. The helper checks the signed-in account and folder before it uploads.
