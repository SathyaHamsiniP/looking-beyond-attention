"""Construct matched questions and search for broad answer coverage."""
from collections import Counter
from itertools import product
import random

import numpy as np

from common import LABELS, OPERANDS, ROOT, TABLE, TRUTHS, read, truth, verify_tables, write

OPERATORS = tuple(TABLE)
ANSWER = "Respond with a single integer between 0 and 6."
COUNTING = ("clean", "distractors", "text")
VISUAL = ("clean", "distractors")


def counts(bits):
    result = {op: sum(bit in accepted for bit in bits) for op, accepted in TABLE.items()}
    assert result["AND"] + result["NAND"] == 6
    assert result["OR"] + result["NOR"] == 6
    assert result["XOR"] + result["XNOR"] == 6
    assert result["XOR"] == result["OR"] - result["AND"]
    assert result["IMPLIES"] == 6 - bits.count("10")
    return result


def choose_layouts(rng, config):
    size = config["images_per_set"]
    compositions = [row for row in product(range(size + 1), repeat=4) if sum(row) == size]
    vectors = []
    for row in compositions:
        bits = [bit for bit, n in zip(TRUTHS, row) for _ in range(n)]
        vectors.append(list(counts(bits).values()))
    features = np.eye(size + 1, dtype=int)[vectors]
    comp = np.asarray(compositions)
    n_sets = config["sets"]
    capacity = config["images_per_truth"]
    expected = size * n_sets / 4

    def score(hist, totals):
        # First cover every answer bin. Then reduce marginal skew and keep the
        # four assignments represented while allowing disjoint image sets.
        if max(totals) > capacity:
            return float("inf")
        return (1000 * (hist == 0).sum() + 5 * (hist == 1).sum()
                + 0.5 * np.square(hist).sum() + 0.95 * np.square(totals - expected).sum())

    best, best_score = None, float("inf")
    for _ in range(6):
        current = [compositions.index(tuple([1, 1, 2, 2]))] * n_sets
        for i in range(0, n_sets, 2):
            current[i] = compositions.index(tuple([2, 2, 1, 1]))
        hist, totals = features[current].sum(axis=0), comp[current].sum(axis=0)
        value = score(hist, totals)
        for step in range(6500):
            index, new = rng.randrange(n_sets), rng.randrange(len(compositions))
            old = current[index]
            new_hist = hist + features[new] - features[old]
            new_totals = totals + comp[new] - comp[old]
            proposed = score(new_hist, new_totals)
            temperature = max(0.15, 8 * (1 - step / 6500))
            if proposed <= value or rng.random() < np.exp((value - proposed) / temperature):
                hist, totals, value = new_hist, new_totals, proposed
                current[index] = new
                if value < best_score:
                    best, best_score = current[:], value
    rng.shuffle(best)
    return [compositions[index] for index in best]


def generate(data):
    verify_tables()
    records = read(data / "scenes.json")["scenes"]
    config = read(ROOT / "config.json")
    rng = random.Random(config["question_seed"])
    groups = {bits: [] for bits in TRUTHS}
    paths = {}
    for record in records:
        bits = truth(record["distractors"]["objects"])
        assert bits == record["truth"] == truth(record["clean"]["objects"])
        groups[bits].append(record["id"])
        paths[record["id"]] = {condition: record[condition]["path"] for condition in VISUAL}
    for ids in groups.values():
        rng.shuffle(ids)
    lookup = {image_id: bits for bits, ids in groups.items() for image_id in ids}
    control_ids = {bits: ids[-config["control_per_truth"]:] for bits, ids in groups.items()}
    sets, questions, controls = [], [], []
    variants = [f"{condition}_{control}" for condition in VISUAL for control in ("single", "operands")]
    for index, composition in enumerate(choose_layouts(rng, config), 1):
        image_ids = [groups[bits].pop(0) for bits, n in zip(TRUTHS, composition) for _ in range(n)]
        rng.shuffle(image_ids)
        bits = [lookup[image_id] for image_id in image_ids]
        set_id = f"set-{index:02}"
        answers = counts(bits)
        sets.append({"id": set_id, "image_ids": image_ids, "truth_assignments": bits, "answers": answers})
        assignments = "\n".join(f"Image {i}: A={bit[0]}, B={bit[1]}" for i, bit in enumerate(bits, 1))
        for op, answer in answers.items():
            visual = (f"You are given six images.\n\n{OPERANDS}\n\n"
                      f"How many of the six images satisfy the Boolean expression {LABELS[op]}?\n\n{ANSWER}")
            text = (f"{assignments}\n\n"
                    f"How many of these assignments satisfy the Boolean expression {LABELS[op]}?\n\n{ANSWER}")
            questions.append({"id": f"{set_id}-{op}", "set_id": set_id, "operator": op,
                              "answer": answer, "image_ids": image_ids,
                              "prompt": {"clean": visual, "distractors": visual, "text": text}})
    assert len({tuple(sorted(row["image_ids"])) for row in sets}) == len(sets)
    assert len({image_id for row in sets for image_id in row["image_ids"]}) == len(sets) * 6
    for bits, ids in control_ids.items():
        for image_id in ids:
            for index, (color, shape) in enumerate((("green", "cube"), ("blue", "sphere"))):
                label = "AB"[index]
                controls.append({"id": f"{image_id}-{label}", "image_ids": [image_id], "operator": label,
                                 "truth": bits, "answer": "yes" if bits[index] == "1" else "no",
                                 "prompt": {variant: f"Is a {color} {shape} present in this image?\nAnswer Yes or No."
                                            for variant in variants if variant.endswith("_operands")}})
    # Match the positive/negative count for every operator while retaining
    # all four truth assignments for each operator in both conditions.
    for op in OPERATORS:
        for positive in (False, True):
            strata = [bits for bits in TRUTHS if (bits in TABLE[op]) == positive]
            for index, bits in enumerate(strata):
                n = 8 // len(strata) + (index < 8 % len(strata))
                for image_id in rng.sample(control_ids[bits], n):
                    controls.append({
                        "id": f"{image_id}-{op}", "image_ids": [image_id], "operator": op,
                        "truth": bits, "answer": "yes" if positive else "no",
                        "prompt": {variant: f"{OPERANDS}\n\nDoes this image satisfy the Boolean expression {LABELS[op]}?\nAnswer Yes or No."
                                   for variant in variants if variant.endswith("_single")},
                    })
    hist = {op: [sum(q["operator"] == op and q["answer"] == count for q in questions)
                 for count in range(7)] for op in OPERATORS}
    prevalence = Counter(bit for row in sets for bit in row["truth_assignments"])
    assert all(min(row) > 0 for row in hist.values())
    assert len(questions) == config["sets"] * len(TABLE)
    control_hist = {op: dict(Counter(q["answer"] for q in controls if q["operator"] == op))
                    for op in (*OPERATORS, "A", "B")}
    evaluation = {"question_seed": config["question_seed"], "truth_tables": {op: sorted(v) for op, v in TABLE.items()},
                  "sets": sets, "questions": questions, "controls": controls, "paths": paths,
                  "answer_histograms_0_to_6": hist, "assignment_frequencies": prevalence,
                  "control_answer_counts_per_visual_condition": control_hist}
    write(data / "evaluation_manifest.json", evaluation)
    for op, distribution in hist.items():
        print(op, distribution)
    print("Assignment frequencies:", dict(prevalence))


if __name__ == "__main__":
    generate(ROOT / "data")

