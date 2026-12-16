"""Non-streaming, single-request adapters. No redirects or implicit retries."""
import http.client
import json
import os
import re
from decimal import Decimal

from .metering import Completion
from .runtime import ROLES


def rate(name):
    value = os.getenv(name, "")
    if not re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,10})?", value):
        raise ValueError(f"Set {name} to a nonnegative USD rate per million tokens")
    return Decimal(value)


class Provider:
    def __init__(self):
        self.model = os.getenv("SCD_MODEL", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}", self.model):
            raise ValueError("Set SCD_MODEL to a model identifier")
        self.input_rate = rate("SCD_INPUT_USD_PER_M")
        self.output_rate = rate("SCD_OUTPUT_USD_PER_M")

    def post(self, connection, path, body, headers):
        try:
            connection.request("POST", path, json.dumps(body),
                               {"Content-Type": "application/json", **headers})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError("Provider request failed")
            return json.load(response)
        finally:
            connection.close()

    def complete(self, instruction, context, max_output_tokens):
        messages = [{"role": "system", "content": instruction},
                    {"role": "user", "content": context}]
        data, content, inputs, outputs = self.chat(messages, max_output_tokens)
        if any(type(n) is not int or n < 0 for n in (inputs, outputs)):
            raise ValueError("Invalid usage")
        cost = (inputs * self.input_rate + outputs * self.output_rate) / 1_000_000
        return Completion(content or "", data["model"], inputs, outputs, cost)


class OpenAI(Provider):
    def __init__(self):
        super().__init__()
        self._key = os.getenv("OPENAI_API_KEY", "")
        if not re.fullmatch(r"[!-~]+", self._key):
            raise ValueError("Set OPENAI_API_KEY")

    def chat(self, messages, limit):
        data = self.post(http.client.HTTPSConnection("api.openai.com", timeout=120),
                         "/v1/chat/completions",
                         dict(model=self.model, messages=messages, max_completion_tokens=limit),
                         {"Authorization": "Bearer " + self._key})
        usage = data["usage"]
        return (data, data["choices"][0]["message"]["content"],
                usage["prompt_tokens"], usage["completion_tokens"])


class Ollama(Provider):
    def chat(self, messages, limit):
        body = dict(model=self.model, messages=messages, stream=False,
                    options={"num_predict": limit, "temperature": 0})
        # Only the integration stage produces a forecast. Leave notes free-form.
        if messages[0]["content"].endswith(ROLES["integration"]):
            body["format"] = {
                "type": "object",
                "properties": {
                    "probability": {"type": "number", "minimum": 0, "maximum": 1},
                    "rationale": {"type": "string"},
                },
                "required": ["probability", "rationale"],
                "additionalProperties": False,
            }
        data = self.post(http.client.HTTPConnection("127.0.0.1", 11434, timeout=120),
                         "/api/chat", body, {})
        if data.get("done") is not True:
            raise ValueError("Incomplete response")
        return data, data["message"]["content"], data["prompt_eval_count"], data["eval_count"]
