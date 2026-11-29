# 11 — When is there enough evidence?

Earlier tasks asked for one rule. But a picture with all three objects fits six rules. Picking one of them discards five answers that the evidence still allows. Here the target is the complete set of rules that fit every picture.

## Follow one chain

A, B and C mean a green cube, a blue sphere and a red cylinder are present. Each row below adds one scene. A 1 means the object is present. The solver keeps a rule only if every scene so far is in its truth table.

| Scene added | Rules still possible |
|---|---|
| 111 | R1, R2, R3, R4, R5, R6 |
| 011 | R1, R2, R3, R4, R5 |
| 001 | R1, R4, R5 |
| 110 | R1, R5 |
| 101 | R1 |

The runner searches the seven saved truth tables for sets with a unique answer. It selects an endpoint for each rule and orders its evidence to cover different levels of ambiguity. Every prefix is a separate question. It can keep several rules, eliminate some, or leave the answer unchanged. The default design has seven chains and 36 prefixes. It covers every candidate count from one to six. The empty set is excluded. No rule accepts 000.

Qwen sees the pictures, the meanings of A/B/C and the seven expressions. It selects all options consistent with every scene. The symbolic control supplies the same evidence as explicit A/B/C values. Each question starts a fresh conversation. All seven cyclic orders move each rule through every position. Only the evaluator sees filenames, bit annotations for the visual task and the correct answers.

The default pool contains 32 variants for each of the eight configurations. All seven chains use distinct files from one another. Prefixes within a chain keep earlier images. The default chain list needs six variants per configuration in a balanced pool for disjointness (48 images).

## Read the measurements

Exact match requires all and only the valid rules. Precision measures how many selected rules fit. Recall measures how many valid rules survived. The report includes both by rule and averaged across presentations. It groups exact match by candidate count. The consistency rate checks whether every selected rule fits, even when the answer misses some valid rules. A malformed list scores zero on exact match and on the presentation-level precision and recall. Its raw text is saved.

The elimination score asks whether all newly excluded rules were present in the prior answer and absent in the next one. The reintroduction rate asks whether a later valid response brings back a rule previously absent from both the evidence-based answer and a parsed prediction. Each rate has its own denominator. Order agreement compares decoded rule sets for the same input. Repeated orders and prefixes share evidence. The paired model and modality summaries weight each chain equally.

A correct symbolic answer paired with a wrong visual answer narrows the difficulty to the visual version of the task. Both versions use the same answer format. The saved adapter was trained to give one answer, so a tendency to select just one option matters here. These tests measure behavior on this rule family.

The report counts valid correct, valid incorrect and invalid-format answers separately. The 95% intervals resample whole chains and keep all their presentations together. Shared configurations and any shared images limit the interpretation.

## Results

Each condition has 36 evidence sets shown in seven answer orders. Both models used the same constrained decoder. It allowed a nonempty list of option numbers in ascending order. All 1,008 answers were scorable.

| Model | Input | Exact set match | Mean precision | Mean recall |
|---|---|---:|---:|---:|
| Pretrained | Visual | 3/252 (1.19%) | 48.81% | 76.88% |
| LoRA | Visual | 3/252 (1.19%) | 52.09% | 59.80% |
| Pretrained | Symbolic | 4/252 (1.59%) | 48.80% | 87.27% |
| LoRA | Symbolic | 8/252 (3.17%) | 57.08% | 75.82% |

![Exact set accuracy by number of consistent rules](../../results/seven-rules/qwen3.5-4b/evidence-sufficiency/comparison.png)

## What the results mean

The models rarely returned the complete set of valid rules. LoRA improved visual precision and lost recall, leaving the exact score at three correct answers. Giving the object facts directly still left exact match below 4% in both models. The failure therefore extends beyond the visual version of this task. The 252 presentations in each condition reuse 36 prefixes from seven chains, so small differences and individual points in the plot should be read with care.

The [saved report](../../results/seven-rules/qwen3.5-4b/evidence-sufficiency/comparison.json) includes scores by rule, order agreement, elimination and chain-level bootstrap intervals.

## Run in Colab

Use the [shared Colab commands](../../code/README.md#run-experiments-11-and-12-in-colab) with experiment 11. The [original 32-image design counts](../../results/seven-rules/qwen3.5-4b/evidence-sufficiency/design.json) describe verified inputs. The published comparison used the 256-image pool and constrained decoder at commit `73ddcf6`.
