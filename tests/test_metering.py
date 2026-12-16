import json
import unittest
import tempfile
from pathlib import Path
from decimal import Decimal

try:
    from agentmeter import AgentMeter, EventKind, JSONLExporter, Outcome
except ModuleNotFoundError:
    AgentMeter = None
else:
    from scd.metering import Completion, run_metered, compare
    from scd.runtime import PLANS


@unittest.skipIf(AgentMeter is None, "install requirements-metering.txt")
class MeteringTests(unittest.TestCase):
    class Fixture:
        def __init__(self, fail_at=None, malformed=False):
            self.calls = 0
            self.fail_at = fail_at
            self.malformed = malformed
        def complete(self, instruction, context, max_output_tokens):
            self.calls += 1
            if self.calls == self.fail_at:
                raise RuntimeError("provider failed")
            text = "invalid" if self.malformed else '{"probability":0.25,"rationale":"fixture"}'
            return Completion(text, "test", 100, 20, Decimal("0.002"), "fixture")

    def test_actual_usage_and_outcome(self):
        for arm, roles in PLANS.items():
            meter = AgentMeter()
            result = run_metered(self.Fixture(), arm, "private evidence", meter)
            self.assertEqual(result.record.outcome, Outcome.SUCCESS)
            self.assertEqual(len(result.record.events), len(roles))
            self.assertEqual(result.record.total_cost, Decimal("0.002") * len(roles))
            self.assertEqual(meter.metrics().input_tokens, 100 * len(roles))
            self.assertEqual(meter.metrics().output_tokens, 20 * len(roles))
            self.assertTrue(result.usage_complete)
            self.assertNotIn("private evidence", json.dumps(result.record.to_dict()))
            for role, event in zip(roles, result.record.events):
                self.assertEqual(event.name, f"{role}:test:fixture")
                self.assertEqual(event.kind, EventKind.MODEL)
                self.assertIsNotNone(event.duration_seconds)

    def test_failed_provider_preserves_recorded_cost(self):
        meter = AgentMeter()
        result = run_metered(self.Fixture(fail_at=2), "scd", "evidence", meter)
        self.assertFalse(result.usage_complete)
        self.assertEqual(result.record.total_cost, Decimal("0.002"))
        self.assertEqual(result.record.outcome, Outcome.FAILURE)
        self.assertEqual(result.record.events[-1].name, "unreported_model_usage")

    def test_invalid_forecast_still_costs_money(self):
        meter = AgentMeter()
        result = run_metered(self.Fixture(malformed=True), "single", "evidence", meter)
        self.assertTrue(result.usage_complete)
        self.assertEqual(result.record.outcome, Outcome.FAILURE)
        self.assertEqual(result.record.total_cost, Decimal("0.002"))

    def test_comparison_scores_and_trace(self):
        meter = AgentMeter()
        report = compare(self.Fixture(), [("evidence", 1)], meter)
        records = meter.exporter.records
        self.assertEqual(len({r.trace_id for r in records}), 1)
        for arm in PLANS:
            self.assertEqual(report[arm]["brier_valid_forecasts"], 0.5625)
            self.assertEqual(report[arm]["forecast_coverage"], 1)
        self.assertEqual(report["scd"]["cost_per_valid_forecast_usd"], "0.014")

    def test_missing_cost_not_reported_as_complete(self):
        report = compare(self.Fixture(fail_at=1), [("evidence", 1)], AgentMeter())
        self.assertFalse(report["single"]["usage_complete"])
        self.assertIsNone(report["single"]["cost_per_valid_forecast_usd"])
        self.assertEqual(report["single"]["brier_failure_penalty"], 1)

    def test_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"events.jsonl"
            meter = AgentMeter(exporter=JSONLExporter(path))
            report = compare(self.Fixture(), [("evidence", 0)], meter)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(records), 3)
            self.assertEqual(report["multi"]["agentmeter"]["successful_tasks"], 1)
