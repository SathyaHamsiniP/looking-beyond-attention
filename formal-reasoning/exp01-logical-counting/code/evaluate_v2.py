"""V2 free-generation readout for the original logical counting benchmark.

Keep the v1 outputs, images and manifest unchanged. Use the same pretrained
model in non-thinking mode and greedy decoding. V2 changes only the output
instructions, generation budget, stop tokens and final-answer parser.
"""
import argparse
import copy
import json
from pathlib import Path
import re

import evaluate as base
import analyse_results as analysis
from common import digest, read

COUNT_SUFFIX = "Respond with a single integer between 0 and 6."
BINARY_SUFFIX = "Answer Yes or No."
COUNT_FINAL = ("You may explain briefly if needed. End your response with a separate "
               "line of the form FINAL: <integer from 0 to 6>. "
               "Replace the placeholder with your answer; do not write anything after that line.")
BINARY_FINAL = ("You may explain briefly if needed. End your response with a separate "
                "line of the form FINAL: Yes or FINAL: No. "
                "Do not write anything after that line.")


def revised_prompt(prompt):
    for old, new in ((COUNT_SUFFIX, COUNT_FINAL), (BINARY_SUFFIX, BINARY_FINAL)):
        if prompt.endswith(old):
            return prompt[:-len(old)] + new
    raise ValueError("Unexpected original prompt suffix.")


def parse_response(response, condition):
    # Only strip known turn-ending tokens at the end; never extract an
    # arbitrary numeral from the model's explanation.
    response = re.sub(r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>))+\s*$",
                      "", response).strip()
    if not response:
        return None
    counting = condition in base.COUNTING
    value = r"[0-6]" if counting else r"yes|no"
    direct = re.fullmatch(value, response, flags=re.I)
    if direct:
        answer = direct.group(0)
    else:
        line = response.splitlines()[-1].strip()
        match = re.fullmatch(
            r"(?:\*\*)?FINAL(?: ANSWER)?\s*:\s*(?:\*\*)?(" + value +
            r")(?:\*\*)?\.?", line, flags=re.I)
        if not match:
            return None
        answer = match.group(1)
    return int(answer) if counting else answer.lower()


class FinalAnswerV2:
    def __init__(self, loaded_model, max_new_tokens=512):
        self.loaded = loaded_model
        tok = loaded_model.processor.tokenizer
        end = tok.convert_tokens_to_ids("<|im_end|>")
        if tok.convert_ids_to_tokens(end) != "<|im_end|>":
            raise ValueError("Could not verify the Qwen conversation-end token.")
        cfg = copy.deepcopy(loaded_model.generation)
        old_eos = cfg.eos_token_id
        eos = [old_eos] if isinstance(old_eos, int) else list(old_eos or [])
        cfg.eos_token_id = sorted(set(eos + [end]))
        cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else end
        cfg.max_new_tokens = int(max_new_tokens)
        if cfg.max_new_tokens < 32:
            raise ValueError("Use a generation budget of at least 32 tokens.")
        self.generation = cfg
        self.metadata = dict(loaded_model.metadata,
                             generation=cfg.to_dict(),
                             readout="v2_free_generation_final_line",
                             prompt_replacements={COUNT_SUFFIX: COUNT_FINAL,
                                                  BINARY_SUFFIX: BINARY_FINAL},
                             parser="whole answer or final labeled line only",
                             v2_sha256=digest(Path(__file__).read_bytes()))

    def __call__(self, prompt, image_paths):
        actual_prompt = revised_prompt(prompt)
        old = self.loaded.generation
        self.loaded.generation = self.generation
        try:
            result = self.loaded(actual_prompt, image_paths)
        finally:
            self.loaded.generation = old
        ids = result["generated_token_ids"]
        result["model_prompt"] = actual_prompt
        result["hit_token_limit"] = (len(ids) >= self.generation.max_new_tokens
                                     and ids[-1] not in self.generation.eos_token_id)
        return result


def install_parser():
    base.parse_response = parse_response
    analysis.parse_response = parse_response


def pilot(model, data, output, conditions):
    """Format-only gate. Do not tune based on whether pilot answers are correct."""
    manifest = read(data / "evaluation_manifest.json")
    # Select a nontrivial set with as many distinct assignments as possible.
    selected = max(manifest["sets"],
                   key=lambda row: len(set(row["truth_assignments"])))
    questions = [q for q in manifest["questions"]
                 if q["set_id"] == selected["id"] and q["operator"] in ("XOR", "NAND")]
    rows = []
    for condition in conditions:
        items = questions if condition in base.COUNTING else [
            next(q for q in manifest["controls"] if condition in q["prompt"])]
        for item in items:
            variant = condition.split("_")[0]
            paths = [] if condition == "text" else [
                data / manifest["paths"][key][variant] for key in item["image_ids"]]
            result = model(item["prompt"][condition], paths)
            prediction = parse_response(result["raw_response"], condition)
            expected = 0 if condition == "text" else 6 if condition in base.COUNTING else 1
            if len(result["image_grid_thw"]) != expected:
                raise RuntimeError("Incorrect number of encoded images.")
            rows.append(dict(result, condition=condition, id=item["id"],
                             answer=item["answer"], prediction=prediction))
            print(condition, item["id"], "parsed:", prediction,
                  "tokens:", len(result["generated_token_ids"]),
                  "tail:", repr(result["raw_response"][-160:]), flush=True)
    base.atomic_write(output / "pilot.json",
                      json.dumps({"metadata": model.metadata, "responses": rows},
                                 ensure_ascii=False, indent=2) + "\n")
    if any(row["prediction"] is None for row in rows):
        raise RuntimeError("V2 pilot still has invalid answers. Inspect pilot.json before running the full benchmark.")
    print("V2 pilot passed answer-format and image-count checks.", flush=True)


def run_v2(loaded_model, data, output, conditions=base.COUNTING,
           max_new_tokens=512, run_pilot=True):
    data, output = Path(data), Path(output)
    if output.name == "baseline":
        raise ValueError("Preserve the original baseline; use baseline_v2.")
    install_parser()
    model = FinalAnswerV2(loaded_model, max_new_tokens=max_new_tokens)
    if run_pilot:
        pilot(model, data, output, conditions)
    base.evaluate(model, data, output, conditions)
    analysis.analyse(output, data)


def analyse_v2(output, data):
    install_parser()
    analysis.analyse(Path(output), Path(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", default="auto", choices=("auto", "float16", "bfloat16"))
    parser.add_argument("--conditions", nargs="+", choices=base.CONDITIONS, default=base.COUNTING)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    args = parser.parse_args()
    if args.analyse_only:
        analyse_v2(args.out, args.data)
    else:
        model = base.Qwen(read(base.ROOT / "config.json")["model"], args.dtype)
        run_v2(model, args.data, args.out, args.conditions,
               args.max_new_tokens, not args.skip_pilot)
