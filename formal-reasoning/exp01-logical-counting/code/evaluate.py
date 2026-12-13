"""Evaluate pretrained Qwen3.5 with independent, resumable conditions."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import tempfile

from PIL import Image

from common import ROOT, digest, read

COUNTING = ("clean", "distractors", "text")
ADDITIONAL = ("clean_single", "distractors_single", "clean_operands", "distractors_operands")
CONDITIONS = COUNTING + ADDITIONAL


def parse_response(response, condition):
    response = response.strip()
    if condition in COUNTING:
        return int(response) if re.fullmatch(r"[0-6]", response) else None
    value = response.lower()
    return value if value in {"yes", "no"} else None


def atomic_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Qwen:
    def __init__(self, settings, dtype):
        import torch
        from huggingface_hub import model_info
        from transformers import AutoProcessor, GenerationConfig, Qwen3_5ForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("Select a CUDA GPU runtime before loading Qwen3.5-4B.")
        if version("transformers") != settings["transformers"]:
            raise RuntimeError(f"Install Transformers {settings['transformers']} before loading the model.")
        if dtype == "auto":
            dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"
        self.torch = torch
        self.device = "cuda:0"
        model_id = settings["id"]
        revision = settings["revision"]
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            revision = model_info(model_id, revision=revision).sha
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype), device_map={"": self.device},
            attn_implementation="sdpa", trust_remote_code=False
        ).eval()
        previous = self.model.generation_config
        self.generation = GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=settings["max_new_tokens"], use_cache=True,
            bos_token_id=previous.bos_token_id, eos_token_id=previous.eos_token_id,
            pad_token_id=previous.pad_token_id,
        )
        self.metadata = {
            "model_id": model_id, "revision": revision, "dtype": dtype, "thinking": False,
            "attention": "sdpa", "resize": "RGB PIL images, default pinned Qwen processor parameters",
            "processor_class": type(self.processor).__name__,
            "image_processor": json.loads(self.processor.image_processor.to_json_string()),
            "generation": self.generation.to_dict(), "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "versions": {name: version(name) for name in
                         ("torch", "torchvision", "transformers", "accelerate", "huggingface-hub", "Pillow", "numpy")},
        }

    def __call__(self, prompt, image_paths):
        images = []
        for path in image_paths:
            with Image.open(path) as source:
                images.append(source.convert("RGB"))
        items = [{"type": "image", "image": image} for image in images]
        items.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": items}]
        template_args = {"add_generation_prompt": True, "enable_thinking": False}
        rendered = self.processor.apply_chat_template(messages, tokenize=False, **template_args)
        if not rendered.endswith("<think>\n\n</think>\n\n"):
            raise RuntimeError("The pinned Qwen chat template did not explicitly close the thinking block.")
        if rendered.count("<|image_pad|>") != len(images):
            raise RuntimeError("The rendered chat template lost image placeholders.")
        batch = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt", **template_args
        )
        grid = batch.get("image_grid_thw")
        grid_rows = [] if grid is None else grid.tolist()
        if len(grid_rows) != len(images) or (images and batch.get("pixel_values") is None):
            raise RuntimeError(f"Expected {len(images)} encoded images, found {len(grid_rows)}.")
        batch = batch.to(self.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**batch, generation_config=self.generation)
        ids = generated[0, batch.input_ids.shape[1]:].tolist()
        eos = self.generation.eos_token_id
        terminal_tokens = {eos} if isinstance(eos, int) else set(eos or ())
        response_ids = ids[:-1] if ids and ids[-1] in terminal_tokens else ids
        options = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
        return {
            "raw_response": self.processor.decode(response_ids, **options),
            "raw_with_special_tokens": self.processor.decode(ids, **options),
            "generated_token_ids": ids, "image_grid_thw": grid_rows, "rendered_template": rendered,
        }


def evaluate(model, data, output, conditions, limit=None):
    manifest_path = data / "evaluation_manifest.json"
    manifest = read(manifest_path)
    metadata = dict(model.metadata, evaluator_sha256=digest(Path(__file__).read_bytes()), manifest_sha256=digest(manifest_path.read_bytes()),
                    scenes_sha256=digest((data / "scenes.json").read_bytes()))
    metadata = json.loads(json.dumps(metadata))
    meta_path = output / "run.json"
    if meta_path.exists():
        if read(meta_path) != metadata:
            raise ValueError("Run settings or data differ from the journal. Use a new output directory.")
    else:
        atomic_write(meta_path, json.dumps(metadata, indent=2) + "\n")
    for condition in conditions:
        candidates = manifest["questions"] if condition in COUNTING else manifest["controls"]
        questions = [question for question in candidates if condition in question["prompt"]]
        if limit is not None:
            questions = questions[:limit]
        journal = output / "raw" / condition
        rows = []
        for item in questions:
            path = journal / (item["id"] + ".json")
            prompt = item["prompt"][condition]
            variant = condition.split("_")[0]
            paths = [] if condition == "text" else [
                manifest["paths"][image_id][variant] for image_id in item["image_ids"]
            ]
            expected_count = 6 if condition in ("clean", "distractors") else 0 if condition == "text" else 1
            if len(paths) != expected_count:
                raise ValueError(f"{item['id']} has an incorrect number of input images.")
            if not path.exists():
                response = model(prompt, [data / name for name in paths])
                record = dict(response, id=item["id"], condition=condition, prompt=prompt, paths=paths,
                              image_ids=item["image_ids"], operator=item["operator"], answer=item["answer"],
                              set_id=item.get("set_id"), truth=item.get("truth"))
                atomic_write(path, json.dumps(record, ensure_ascii=False) + "\n")
                print(condition, item["id"], repr(record["raw_response"]), flush=True)
            record = read(path)
            rows.append(dict(record, prediction=parse_response(record["raw_response"], condition)))
        summary = Counter(row["prediction"] is not None for row in rows)
        atomic_write(output / f"{condition}.jsonl",
                     "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        print(f"{condition}: {len(rows)} completed, {summary[False]} invalid")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=COUNTING)
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    model = Qwen(read(ROOT / "config.json")["model"], args.dtype)
    evaluate(model, args.data, args.out, args.conditions, args.limit)

