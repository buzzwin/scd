import json
from pathlib import Path
import unittest

from scd.benchmark import dataset
from scd.reference import reference, SyntheticModel
from scd.runtime import run, ROLES
from scripts.compare_runs import compare


class ReferenceTests(unittest.TestCase):
    def test_history_excludes_test_seed(self):
        ref = reference(707)
        self.assertEqual(ref["rate"], sum(y for _, y in dataset(2026, 10000)) / 10000)
        self.assertEqual(ref, reference(708))
        self.assertNotEqual(reference(-2026)["seed"], 2026)

    def test_budget_and_final_schema_trigger(self):
        calls = []

        class Capture:
            def complete(self, instruction, context, limit):
                calls.append((instruction, limit))
                return '{"probability":0.1,"rationale":"ok"}'

        run(SyntheticModel(Capture(), reference(707)), "scd", "data", 896)
        self.assertEqual(sum(limit for _, limit in calls), 896)
        self.assertGreater(calls[-1][1], 128)
        self.assertTrue(calls[-1][0].endswith(ROLES["integration"]))
        self.assertTrue(all("Historical outage probability" in text for text, _ in calls))

    def test_paired_run_and_mismatch(self):
        path = Path(__file__).resolve().parents[1] / "results/ollama-qwen/benchmark.jsonl"
        lines = path.read_text().splitlines()
        config = json.loads(lines[0])
        config["reference"] = {"rate": .2}
        updated = [json.dumps(config)] + lines[1:]
        report = compare(lines, updated, draws=20)
        self.assertEqual(report["arms"]["single"]["rerun_minus_previous"]["brier"]["ci95"], [0, 0])
        self.assertAlmostEqual(report["baselines"]["0.2"]["brier"], .34)
        config["dataset_sha256"] = "other"
        with self.assertRaises(ValueError):
            compare(lines, [json.dumps(config)] + lines[1:], draws=20)
