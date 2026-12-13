# Meeting brief · Visual logical satisfaction counting

**Question.** Can pretrained Qwen3.5-4B evaluate a specified Boolean expression for each of six images and count the satisfying images? How does accuracy change when scene object count no longer distinguishes the truth assignments?

**Design.** A is the presence of a green cube and B is the presence of a blue sphere. We test AND, OR, XOR, NAND, NOR, XNOR and implication. The dataset has 160 clean images with zero to two objects and 160 matched images with three objects each. The full scene is rendered twice using the same target geometry, camera and lighting parameters. Green spheres, blue cubes and other distractors make colour or shape alone insufficient for recognizing an operand.

**Benchmark ready.** There are 20 six-image sets and 140 questions per visual condition. Every operator covers each possible answer from 0 to 6. Across the 120 distinct main evaluation images, the four assignment counts are 30 for 00, 28 for 01, 30 for 10 and 32 for 11. The most frequent answer is 6, which gives a pooled fixed-answer baseline of 31/140 (22.1%). Per-operator answer distributions still differ. The image set is the unit of paired analysis. All 480 object silhouettes passed the clipping and overlap audit. The contact sheet shows 16 matched pairs covering all four assignments.


| Operator | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AND | 7 | 5 | 3 | 2 | 1 | 1 | 1 |
| OR | 1 | 1 | 1 | 2 | 2 | 5 | 8 |
| XOR | 3 | 3 | 3 | 3 | 3 | 2 | 3 |
| NAND | 1 | 1 | 1 | 2 | 3 | 5 | 7 |
| NOR | 8 | 5 | 2 | 2 | 1 | 1 | 1 |
| XNOR | 3 | 2 | 3 | 3 | 3 | 3 | 3 |
| IMPLIES | 1 | 1 | 1 | 2 | 2 | 5 | 8 |

**Model results pending.** The local runtime had CPU-only PyTorch. The offline tests exercised the parser, controls, resume logic and analysis using simulated responses. No Qwen3.5-4B accuracy, control outcome or paired difference is available yet.

**Interpretation.** An accuracy drop in the distractor condition could reflect loss of the object-count shortcut, harder object recognition, harder colour–shape binding, or higher visual complexity. The 140-question text control tests logic and aggregation with explicit truth assignments. The balanced single-image control tests Boolean evaluation without aggregation. Operand recognition tests perception directly. Text-only success and correct visual counts do not identify the model’s reasoning mechanism.

**Next run.** Run the clean, distractor and text controls, then inspect paired per-set accuracy, invalid response rates, logical consistency and per-operator error patterns. Use the single-image and operand controls to localize errors. A follow-up can vary distractor similarity at fixed total object count and replicate across operand pairs or image-set sizes. The current twenty sets are a preliminary baseline.

