import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

try:
    import agentmeter
except ModuleNotFoundError:
    agentmeter = None
else:
    from scd.experiment import main
    from scd.providers import OpenAI, Ollama


@unittest.skipUnless(agentmeter, "install requirements-metering.txt")
@patch.dict(os.environ, SCD_MODEL="model", OPENAI_API_KEY="test-secret",
            SCD_INPUT_USD_PER_M="2", SCD_OUTPUT_USD_PER_M="4")
class Experiments(unittest.TestCase):
    @patch.object(OpenAI, "post")
    def test_openai(self, post):
        post.return_value = dict(model="actual", choices=[dict(message=dict(content="ok"))],
                                 usage=dict(prompt_tokens=10, completion_tokens=5))
        result = OpenAI().complete("system", "x", 70)
        self.assertEqual(result.cost_usd, Decimal("0.00004"))
        self.assertEqual(result.model, "actual")
        self.assertEqual(post.call_args.args[2]["max_completion_tokens"], 70)
        del post.return_value["usage"]
        with self.assertRaises(KeyError):
            OpenAI().complete("system", "x", 70)

    def test_config(self):
        del os.environ["OPENAI_API_KEY"]
        with self.assertRaises(ValueError):
            OpenAI()
        os.environ["SCD_INPUT_USD_PER_M"] = "NaN"
        with self.assertRaises(ValueError):
            Ollama()

    @patch.object(Ollama, "post")
    def test_paired(self, post):
        post.return_value = dict(model="model", done=True, prompt_eval_count=5, eval_count=4,
                                 message=dict(content='{"probability":0.75,"rationale":"hidden"}'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"out.jsonl"
            source = Path(folder)/"cases"
            source.write_text('{"evidence":"private","outcome":1}')
            main(["--provider", "ollama", "--input", str(source), "--output", str(path)])
            raw = path.read_text()
        for value in ["private", "hidden", "test-secret"]:
            self.assertNotIn(value, raw)
        config, single, multi, scd, summary = map(json.loads, raw.splitlines())
        self.assertEqual(len({a["agentmeter"]["trace_id"] for a in (single, multi, scd)}), 1)
        calls = post.call_args_list
        for group in (calls[:1], calls[1:5], calls[5:]):
            self.assertEqual(sum(c.args[2]["options"]["num_predict"] for c in group), 1400)
            self.assertTrue(all("format" not in c.args[2] for c in group[:-1]))
            schema = group[-1].args[2]["format"]
            self.assertEqual(schema["required"], ["probability", "rationale"])
            self.assertEqual(schema["properties"]["probability"]["type"], "number")
            for call in group:
                self.assertEqual(call.args[2]["options"]["temperature"], 0)
                self.assertEqual(call.args[3], {})
                context = json.loads(call.args[2]["messages"][1]["content"])
                self.assertEqual(context["evidence"], "private")
                self.assertNotIn("outcome", context)
        for arm in summary["arms"].values():
            self.assertEqual(arm["accuracy_valid"], 1)
            self.assertEqual(arm["ece_10_valid"], .25)
            self.assertEqual(arm["brier_valid_forecasts"], .0625)

    @patch.object(Ollama, "post")
    def test_missing_usage(self, post):
        from scd.metering import compare
        post.return_value = dict(model="model", done=True, message=dict(content="ok"))
        report = compare(Ollama(), [("private", 0)], agentmeter.AgentMeter())
        for arm in report.values():
            self.assertEqual(arm["failures"], 1)
            self.assertIsNone(arm["cost_per_valid_forecast_usd"])
            self.assertIsNone(arm["ece_10_valid"])
