"""Offline regression checks. No model weights, remote services or GPU."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from analyse_results import analyse
from common import ROOT, TABLE, read, verify_tables
from evaluate import evaluate, parse_response
from generate_questions import counts


class FakeModel:
    metadata = {"fake": True}

    def __init__(self):
        self.number = 0

    def __call__(self, prompt, paths):
        assert all(path.is_file() for path in paths)
        self.number += 1
        response = "I think 2." if self.number % 4 == 0 else "2"
        return {"raw_response": response, "image_grid_thw": [[1, 4, 4]] * len(paths)}


class Pipeline(unittest.TestCase):
    def test_truth_and_parser(self):
        verify_tables()
        self.assertEqual(counts(["11", "01", "00", "10", "10", "11"]),
                         dict(zip(TABLE, [2, 5, 3, 4, 1, 3, 4])))
        self.assertEqual(parse_response(" 0\n", "clean"), 0)
        for value in ("0.", "1 or 2", "07", "7", "-1", "ï¼–"):
            self.assertIsNone(parse_response(value, "clean"))
        self.assertEqual(parse_response("Yes", "clean_single"), "yes")
        self.assertIsNone(parse_response("Yes.", "clean_single"))

    def test_manifest_and_controls(self):
        manifest = read(ROOT / "data" / "evaluation_manifest.json")
        self.assertEqual(len(manifest["questions"]), 140)
        self.assertEqual(len({image_id for row in manifest["sets"] for image_id in row["image_ids"]}), 120)
        for op in TABLE:
            self.assertGreater(min(manifest["answer_histograms_0_to_6"][op]), 0)
            selected = [row for row in manifest["controls"] if row["operator"] == op]
            self.assertEqual(Counter(row["answer"] for row in selected), {"yes": 8, "no": 8})
            self.assertEqual({row["truth"] for row in selected}, {"00", "01", "10", "11"})

    def test_resume_and_analysis(self):
        data = ROOT / "data"
        with TemporaryDirectory() as folder:
            out = Path(folder)
            fake = FakeModel()
            evaluate(fake, data, out, ["clean"], limit=3)
            evaluate(fake, data, out, ["clean"], limit=7)
            self.assertEqual(fake.number, 7)
            evaluate(fake, data, out, ["distractors"], limit=7)
            rows = [json.loads(line) for line in (out / "distractors.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 7)
            evaluate(fake, data, out, ["text"], limit=1)
            text = json.loads((out / "text.jsonl").read_text().splitlines()[0])
            self.assertEqual(text["image_grid_thw"], [])
            self.assertTrue(text["prompt"].startswith("Image 1: A="))
            analyse(out, data)
            metrics = read(out / "metrics" / "summary.json")
            self.assertEqual(metrics["paired"]["n_sets"], 1)
            self.assertFalse(metrics["clean"]["complete"])
            self.assertEqual(metrics["clean"]["invalid_response_rate"], 1 / 7)
            self.assertEqual(len(list((out / "plots").glob("*.png"))), 6)


if __name__ == "__main__":
    unittest.main()

