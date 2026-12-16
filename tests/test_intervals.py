import json
from pathlib import Path
import unittest

from scripts.intervals import analyze, percentile, scores


class IntervalTests(unittest.TestCase):
    def setUp(self):
        self.lines = (Path(__file__).resolve().parents[1] /
                      "results/ollama-qwen/benchmark.jsonl").read_text().splitlines()

    def test_scores_and_replay(self):
        report = analyze(self.lines, 100)
        self.assertEqual(report, analyze(self.lines, 100))
        for arm, metrics in report["summary"].items():
            result = report["results"][arm]
            self.assertEqual(result["accuracy"]["estimate"], metrics["accuracy_valid"])
            self.assertEqual(result["ece_10"]["estimate"], metrics["ece_10_valid"])
            self.assertEqual(result["brier"]["estimate"], metrics["brier_valid_forecasts"])
            meter = metrics["agentmeter"]
            self.assertEqual(result["tokens_per_attempt"]["estimate"],
                             (meter["input_tokens"] + meter["output_tokens"]) / 4)
        self.assertAlmostEqual(percentile([0, 10], .025), .25)

    def test_identical_predictions_have_zero_paired_difference(self):
        rows = list(map(json.loads, self.lines))
        for row in rows[1:-1]:
            row["probability"] = row["case"] / 4
        report = analyze(map(json.dumps, rows), 100)
        for metric in ("accuracy", "brier", "ece_10"):
            self.assertEqual(report["results"]["single minus scd"][metric]["ci95"], [0, 0])

    def test_common_cases_exclude_failure_for_every_arm(self):
        rows = list(map(json.loads, self.lines))
        rows[1]["probability"] = None
        report = analyze(map(json.dumps, rows), 100)
        self.assertEqual(report["common_valid_cases"], 3)
        self.assertEqual(report["common_valid_scores"]["scd"]["accuracy"], 2/3)

    def test_failure(self):
        row = json.loads(self.lines[1])
        row.update(probability=None, usage_complete=False)
        result = scores([row])
        self.assertIsNone(result["accuracy"])
        self.assertIsNone(result["tokens_per_attempt"])
        self.assertGreater(result["seconds_per_attempt"], 0)

    def test_incomplete_or_duplicate(self):
        for lines in (self.lines[:-1], self.lines[:1] + self.lines[2:],
                      self.lines[:2] + self.lines[1:]):
            with self.assertRaises(ValueError):
                analyze(lines, 10)
