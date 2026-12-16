import json
import unittest
from scd.runtime import run, parse_forecast, PLANS
from scd.benchmark import evaluate, dataset, forecasts

class FakeModel:
    def __init__(self):
        self.calls = []
    def complete(self, instruction, context, max_output_tokens):
        self.calls.append((instruction, json.loads(context), max_output_tokens))
        return '{"probability":0.3,"rationale":"test fixture"}'

class Tests(unittest.TestCase):
    def test_plan_and_budget(self):
        for arm, roles in PLANS.items():
            m = FakeModel()
            result = run(m, arm, "sealed evidence", 1400)
            self.assertEqual(result.probability, .3)
            self.assertEqual(len(m.calls), len(roles))
            self.assertEqual(sum(c[2] for c in m.calls), 1400)
            self.assertTrue(all(c[1]["evidence"] == "sealed evidence" for c in m.calls))
            self.assertEqual(len(m.calls[-1][1]["prior_stage_outputs"]), len(roles)-1)
    def test_invalid_probability(self):
        for p in [-1, 2, float("nan"), True, "0.5"]:
            with self.assertRaises(ValueError):
                parse_forecast(json.dumps({"probability":p,"rationale":"x"}))
    def test_reproducible(self):
        self.assertEqual(evaluate(), evaluate())
    def test_metrics(self):
        r = evaluate(cases=10)
        self.assertEqual(r["cases"],10)
        for m in r["results"].values():
            self.assertTrue(0 <= m["brier"] <= 1)
            self.assertGreaterEqual(m["log_loss"],0)
    def test_forecasts(self):
        for e,y in dataset(8,25):
            self.assertIn(y,(0,1))
            self.assertTrue(all(0 < p < 1 for p in forecasts(e).values()))
    def test_budget_guard(self):
        with self.assertRaises(ValueError):
            run(FakeModel(),"scd","x",10)

if __name__ == "__main__":
    unittest.main()
