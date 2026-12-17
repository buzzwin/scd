import json
import unittest

from scd.runtime import ABLATIONS, PLANS, READOUT, ROLES, limits, run


class AblationTests(unittest.TestCase):
    def test_caps(self):
        self.assertEqual(len(ABLATIONS), 8)
        for budget in (448, 896, 1400):
            full = limits("scd", budget)
            self.assertEqual(sum(full.values()), budget)
            for role in ROLES:
                arm = "without_" + role
                self.assertEqual(limits(arm, budget), {k: v for k, v in full.items() if k != role})
                self.assertEqual(ABLATIONS[arm], tuple(limits(arm, budget)))
        self.assertEqual(set(PLANS), {"single", "multi", "scd"})

    def test_readout_and_context(self):
        class Capture:
            def complete(self, instruction, context, limit):
                calls.append((instruction, json.loads(context)))
                return '{"probability":0.25,"rationale":"fixture"}'

        for arm, roles in ABLATIONS.items():
            calls = []
            self.assertEqual(run(Capture(), arm, "sealed", 896).probability, .25)
            self.assertEqual(len(calls), len(roles))
            for i, (instruction, context) in enumerate(calls):
                self.assertEqual(context["evidence"], "sealed")
                notes = context["prior_stage_outputs"]
                self.assertEqual(tuple(note["role"] for note in notes), roles[:i])
                self.assertIn(ROLES[roles[i]], instruction)
                self.assertEqual(instruction.endswith(READOUT), i == len(roles) - 1)
                if arm == "without_integration":
                    self.assertNotIn(ROLES["integration"], instruction)
