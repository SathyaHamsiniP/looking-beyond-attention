# Visual logical satisfaction counting

This first formal-reasoning experiment asks pretrained Qwen3.5-4B to count how many of six images satisfy a specified Boolean expression. The operands are **A**, presence of a green cube, and **B**, presence of a blue sphere. No fine-tuning or adapter is used.

## Benchmark

| A B | Clean content | Targets + distractors |
| --- | --- | --- |
| 00 | Empty | 0 + 3 |
| 01 | Blue sphere | 1 + 2 |
| 10 | Green cube | 1 + 2 |
| 11 | Green cube and blue sphere | 2 + 1 |

There are 40 scenes per assignment in each condition. Each pair uses one three-object scene and renders it with and without its distractors. A shared camera, lights, background, target geometry, colour, rotation, and material are recorded. Cast shadows can change when distractors are removed. Three slots are generated before assigning shapes or roles. Their layout uses a bound that applies to all shapes. Uniformly sampled distractors exclude both target pairs and can share target colours or target shapes. A camera-compatible clipping and clearance constraint applies identically to every truth assignment.

The twenty disjoint six-image sets use 120 scene IDs. Image IDs, order, questions and labels match across both visual conditions. The controls include 140 text-only questions, 112 single-image questions per visual condition (8 positive and 8 negative for each operator, all four truth assignments per operator), and 64 operand questions per visual condition (16 positive and 16 negative per operand). The control pool is balanced across truth assignments and reused across some control questions. The seven operators within a main set share the same inputs.

Ground truth is computed from object attributes after independently checking the explicit truth table. The manifest covers all answers 0 through 6 for all operators. Operator and answer frequencies still differ because the rules accept different truth assignments. For example, AND counts only 11, whereas NAND counts the other three assignments. Evaluate each operator against its own answer distribution. Across all 140 questions, the always-6 predictor scores 31/140 (22.1%). Report operator-wise frequency baselines and answer distributions alongside accuracy.

## Files and reproduction

The portable `logical_counting_bundle.zip` contains the exact rendered PNGs, scene metadata, checksums, validation report, contact sheet, manifest, scripts, and notebook. Extract it as one directory, or place it in the root of My Drive for the notebook. The main repository retains scripts, configuration, and metadata independently of the PNG archive. The verified bundle SHA-256 is `5c4c8512816995dab1063c3eac9cfc5683095c11f9860003ae1c563aeb1419dd`.

Run these commands from this experiment directory to regenerate the dataset and manifest:

```bash
python -m pip install -r requirements.txt
python code/generate_dataset.py --workers 4
python code/validate_dataset.py --replay
python code/generate_questions.py
python -m unittest discover -s tests
```

The 448×320 scenes use two samples per pixel axis, 0.5 camera jitter and 1.0 light jitter. The renderer used for benchmark creation ran with Python 3.12.6, NumPy 2.4.6 and Pillow 12.2.0 on Windows. The portable bundle preserves the actual PNGs byte for byte. PNG encoding or floating-point arithmetic can vary by platform or package version. Geometry QA uses per-object silhouettes at the rendering resolution and supersampling rate. It rejects projected overlap, clipping within 3 pixels of the frame and silhouettes smaller than 200 square pixels. Replay checks rendered pixels against the metadata and accepts a maximum difference of one RGB value per channel.

## Colab inference

Open the separate Google Drive copy of `logical_counting_colab.ipynb` in Colab (or upload the notebook included in the portable bundle) and select a GPU runtime. The notebook is maintained outside the Git repository; Python scripts are the canonical implementation. A T4 uses float16, while an L4 or A100 defaults to bfloat16. Keep the GPU type, precision, software versions and dataset fixed when resuming an output directory. Use the setup cell to select conditions. Run the smoke test before the full baseline. The model loads once and serves every selected condition. Rerunning with the same results path skips completed questions. Each response is saved atomically in a separate JSON file in Drive and exported to JSONL at the end of a condition. An interrupted run can be analysed directly from its saved response files.

The model is Qwen/Qwen3.5-4B at `bbaaae1f57d79c7bf696d619ffbbb0c2c8e5ef98`, with Transformers 5.7.0, `AutoProcessor`, and `Qwen3_5ForConditionalGeneration`. Images are handed to the processor in manifest order as separate RGB inputs. The processor checks require six image placeholders and six image-grid rows in every multi-image request. The chat template uses `enable_thinking=False` and the evaluator verifies the closed thinking block. Generation uses greedy decoding, SDPA, and at most 16 new tokens. Prompts define the visual operands and name the operators without giving truth tables or operator definitions. The text control supplies the explicit bits. No multiple-choice format is used.

The parser accepts a single ASCII digit from 0 to 6 after trimming surrounding whitespace. For controls it accepts an entire case-insensitive Yes or No response. The parser ignores only the terminal EOS token and surrounding whitespace. Raw decoding with special tokens, response text, token IDs and image grids are preserved. Invalid responses count as incorrect for accuracy. Error means and error sign frequencies have valid-response denominators, with additional over/under frequencies using the all-response denominator. Consistency is reported over valid sets and over all complete sets. The paired estimate is distractor minus clean accuracy with resampling at the image-set level. Images are disjoint across the twenty main sets, so no cross-set image reuse occurs in the counting analysis. The bootstrap describes variability across this designed sample.

## Interpretation

The clean condition permits shortcut strategies such as treating one object as evidence for XOR. Equalizing the object count removes that cue, while the added objects also increase scene complexity and can affect illumination on the targets. A drop therefore has multiple plausible explanations. The operand and single-image controls help locate where errors appear. Text-only accuracy measures rule application and aggregation on explicit inputs. It cannot establish an equivalent mechanism for images. Correct counts do not identify a symbolic reasoning process. This is a preliminary test with one operand pair and one image-set size.

No pretrained-model outputs are included. The local runtime had CPU-only PyTorch. Offline tests cover truth tables, strict parsing, control balance, resumability and analysis, and the notebook was checked for Python syntax.

## Attribution

The renderer in `code/renderer/raytracer.py` is from Roshan Singh's looking-beyond-attention repository at commit [71ee6120e129bd466f5cc99745a20060e61403b6](https://github.com/RoshanYSingh23/looking-beyond-attention/tree/71ee6120e129bd466f5cc99745a20060e61403b6). The new generator uses his camera, light jitter, primitives and colour vocabulary. Roshan's generator, operator tables, operator controls and fair pool informed compatibility checks. The fair pool has 0–1 extra objects and a default filler path, so it is unsuitable for either controlled condition. Its model routing sends a Qwen identifier without “vl” to the text backend. The new evaluator follows the image preparation and explicit thinking configuration in Sathya's prior [Qwen3.5 inference path](https://github.com/SathyaHamsiniP/looking-beyond-attention/blob/418945a2afd97d50155fd6271250429d450cdd46/benchmark/code/06-lora/lora_7rules.py) and the official [model card](https://huggingface.co/Qwen/Qwen3.5-4B) and [Transformers documentation](https://huggingface.co/docs/transformers/v5.7.0/en/model_doc/qwen3_5).

