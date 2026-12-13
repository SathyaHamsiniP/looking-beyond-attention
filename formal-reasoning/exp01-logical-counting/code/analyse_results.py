"""Summarize completed model responses and compare matched image sets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, TABLE, read, write
from evaluate import CONDITIONS, COUNTING, parse_response

CHECKS = {
    "AND + NAND = 6": (("AND", "NAND"), lambda a, b: a + b == 6),
    "OR + NOR = 6": (("OR", "NOR"), lambda a, b: a + b == 6),
    "XOR + XNOR = 6": (("XOR", "XNOR"), lambda a, b: a + b == 6),
    "XOR = OR − AND": (("XOR", "OR", "AND"), lambda a, b, c: a == b - c),
}


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def correct(row):
    return row["prediction"] == row["answer"]


def statistics(rows, counting):
    total = len(rows)
    valid = [row for row in rows if row["prediction"] is not None]
    actual = Counter(str(row["answer"]) for row in rows)
    predictions = Counter("invalid" if row["prediction"] is None else str(row["prediction"]) for row in rows)
    accuracy = {
        value: fraction(sum(correct(row) for row in rows if str(row["answer"]) == value), count)
        for value, count in sorted(actual.items())
    }
    modes = [label for label, count in sorted(actual.items()) if count == max(actual.values())]
    result = {
        "total": total, "valid": len(valid), "exact_accuracy": fraction(sum(map(correct, rows)), total),
        "invalid_response_rate": fraction(total - len(valid), total), "true_frequency": dict(actual),
        "predicted_frequency": dict(predictions), "accuracy_by_answer": accuracy,
        "most_frequent_answers": modes, "most_frequent_answer_accuracy": fraction(max(actual.values()), total),
    }
    if counting:
        errors = [row["prediction"] - row["answer"] for row in valid]
        result.update({
            "mean_absolute_error_valid": fraction(sum(map(abs, errors)), len(errors)),
            "mean_signed_error_valid": fraction(sum(errors), len(errors)),
            "overcount_frequency_valid": fraction(sum(error > 0 for error in errors), len(errors)),
            "undercount_frequency_valid": fraction(sum(error < 0 for error in errors), len(errors)),
            "overcount_fraction_all": fraction(sum(error > 0 for error in errors), total),
            "undercount_fraction_all": fraction(sum(error < 0 for error in errors), total),
            "error_frequency_valid": dict(Counter(map(str, errors))),
        })
    return result


def by_set(rows):
    result = defaultdict(dict)
    for row in rows:
        result[row["set_id"]][row["operator"]] = row
    return {key: value for key, value in result.items() if set(value) == set(TABLE)}


def consistency(rows):
    complete = by_set(rows)
    result = {}
    for label, (operators, respects) in CHECKS.items():
        values = [tuple(rows[op]["prediction"] for op in operators) for rows in complete.values()]
        valid = [args for args in values if None not in args]
        coherent = sum(respects(*args) for args in valid)
        result[label] = {
            "sets": len(values), "valid_sets": len(valid), "consistent_sets": coherent,
            "rate_valid": fraction(coherent, len(valid)), "rate_all": fraction(coherent, len(values)),
        }
    return result


def paired(clean, distractors):
    a, b = by_set(clean), by_set(distractors)
    ids = sorted(a.keys() & b.keys())
    changes = []
    for key in ids:
        if any(a[key][op]["answer"] != b[key][op]["answer"] for op in TABLE):
            raise ValueError(f"Paired labels disagree for {key}.")
        before = sum(map(correct, a[key].values())) / len(TABLE)
        after = sum(map(correct, b[key].values())) / len(TABLE)
        changes.append({"set_id": key, "clean": before, "distractors": after, "difference": after - before})
    differences = np.array([row["difference"] for row in changes])
    if not len(differences):
        return {"n_sets": 0, "sets": []}
    rng = np.random.default_rng(20921)
    bootstrap = rng.choice(differences, (10000, len(differences)), replace=True).mean(axis=1)
    return {"n_sets": len(ids), "direction": "distractors minus clean", "sets": changes,
            "mean_accuracy_difference": float(differences.mean()),
            "bootstrap_percentile_95_ci": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            "bootstrap_seed": 20921, "bootstrap_replicates": 10000}


def read_results(results, manifest, condition):
    candidates = manifest["questions"] if condition in COUNTING else manifest["controls"]
    expected = {row["id"]: row for row in candidates if condition in row["prompt"]}
    # Journals are authoritative and include responses from an interrupted run.
    files = sorted((results / "raw" / condition).glob("*.json"))
    rows = [read(path) for path in files]
    export = results / f"{condition}.jsonl"
    if not rows and export.exists():
        rows = [json.loads(line) for line in export.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = set()
    for row in rows:
        q = expected.get(row["id"])
        if (q is None or row["id"] in ids or row["condition"] != condition
                or any(row.get(key) != q.get(key) for key in ("answer", "operator", "set_id", "image_ids"))
                or row["prompt"] != q["prompt"][condition]):
            raise ValueError(f"Result does not match the manifest: {condition}/{row['id']}.")
        ids.add(row["id"])
        row["prediction"] = parse_response(row["raw_response"], condition)
    return rows, len(expected)


def bars(ax, labels, series):
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    for index, (name, values) in enumerate(series.items()):
        ax.bar(x + (index - (len(series) - 1) / 2) * width, values, width, label=name)
    ax.set_xticks(x, labels)
    ax.legend()


def make_plots(output, rows, summary):
    output.mkdir(parents=True, exist_ok=True)
    visual = {key: summary[key] for key in COUNTING if key in summary}
    if not visual:
        return

    def save(fig, name):
        fig.savefig(output / f"{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    def condition_name(key):
        return f"{key} ({summary[key]['total']}/{summary[key]['expected']})"

    fig, ax = plt.subplots(figsize=(10, 4))
    bars(ax, list(TABLE), {condition_name(key): [result["by_operator"].get(op, {}).get("exact_accuracy", np.nan)
                         for op in TABLE] for key, result in visual.items()})
    ax.set(ylabel="Exact accuracy", ylim=(0, 1))
    save(fig, "operator_accuracy")

    fig, ax = plt.subplots(figsize=(9, 4))
    labels = ("Absolute error", "Signed error")
    bars(ax, labels, {condition_name(key): [np.nan if value is None else value for value in
                      (result["mean_absolute_error_valid"], result["mean_signed_error_valid"])]
                      for key, result in visual.items()})
    ax.set_ylabel("Mean error, valid responses")
    save(fig, "counting_error")

    fig, axes = plt.subplots(1, len(visual), figsize=(5 * len(visual), 4), squeeze=False)
    matrices = []
    for key in visual:
        heat = np.zeros((7, 8), dtype=int)
        for row in rows[key]:
            heat[row["answer"], row["prediction"] if row["prediction"] is not None else 7] += 1
        matrices.append(heat)
    vmax = max(matrix.max() for matrix in matrices)
    for ax, (key, heat) in zip(axes[0], zip(visual, matrices)):
        im = ax.imshow(heat, vmin=0, vmax=vmax, cmap="Blues")
        ax.set(xticks=range(8), xticklabels=[*range(7), "invalid"], yticks=range(7),
               xlabel="Predicted count", ylabel="True count", title=condition_name(key))
    fig.colorbar(im, ax=list(axes[0]), shrink=0.75, label="Questions")
    save(fig, "predicted_vs_true")

    fig, axes = plt.subplots(len(visual), 1, figsize=(9, 3 * len(visual)), squeeze=False)
    frequencies = [*map(str, range(7)), "invalid"]
    for ax, (key, result) in zip(axes[:, 0], visual.items()):
        bars(ax, frequencies, {label: [result[field].get(value, 0) for value in frequencies]
                               for label, field in (("True", "true_frequency"), ("Predicted", "predicted_frequency"))})
        ax.set(ylabel="Questions", title=condition_name(key))
    fig.tight_layout()
    save(fig, "answer_frequencies")

    fig, ax = plt.subplots(figsize=(11, 4))
    bars(ax, list(CHECKS), {condition_name(key): [result["consistency"][label]["rate_all"]
                         if result["consistency"][label]["rate_all"] is not None else np.nan
                         for label in CHECKS] for key, result in visual.items()})
    ax.set(ylabel="Consistent fraction of complete sets", ylim=(0, 1))
    save(fig, "logical_consistency")

    changes = summary.get("paired", {}).get("sets", [])
    if changes:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar([row["set_id"] for row in changes], [row["difference"] for row in changes])
        ax.axhline(0, color="black", linewidth=0.6)
        ax.tick_params(axis="x", rotation=50)
        ax.set(ylabel="Accuracy change (distractors − clean)", ylim=(-1, 1))
        save(fig, "paired_accuracy")


def analyse(results, data):
    manifest = read(data / "evaluation_manifest.json")
    all_rows, summary = {}, {}
    for condition in CONDITIONS:
        rows, expected = read_results(results, manifest, condition)
        if not rows:
            continue
        all_rows[condition] = rows
        is_counting = condition in COUNTING
        summary[condition] = statistics(rows, is_counting)
        summary[condition]["expected"] = expected
        summary[condition]["complete"] = expected == len(rows)
        groups = defaultdict(list)
        for row in rows:
            groups[row["operator"]].append(row)
        summary[condition]["by_operator"] = {op: statistics(group, is_counting) for op, group in groups.items()}
        if is_counting:
            summary[condition]["consistency"] = consistency(rows)
        else:
            summary[condition]["by_truth"] = {
                bits: statistics([row for row in rows if row["truth"] == bits], False)
                for bits in sorted({row["truth"] for row in rows})
            }
    if not all_rows:
        print("No model responses found.")
        return
    if "clean" in all_rows and "distractors" in all_rows:
        summary["paired"] = paired(all_rows["clean"], all_rows["distractors"])
    write(results / "metrics" / "summary.json", summary)
    make_plots(results / "plots", all_rows, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    analyse(args.results, args.data)

