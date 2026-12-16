"""Offline AgentMeter smoke demo. No real model usage or charges are implied."""
import argparse
import json
from decimal import Decimal
from dataclasses import asdict
from agentmeter import AgentMeter, JSONLExporter
from .benchmark import dataset
from .metering import Completion, compare


class FixtureModel:
    def complete(self, instruction, context, max_output_tokens):
        # Identical forecast across arms on purpose. These counters and costs
        # are artificial fixtures, not tokenizer measurements or provider fees.
        text = '{"probability":0.15,"rationale":"fixed test fixture"}'
        return Completion(text, "offline-fixture", 120, 24, Decimal("0.001"), "fixture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=10)
    parser.add_argument("--seed", type=int, default=707)
    parser.add_argument("--budget", type=int, default=1400)
    parser.add_argument("--jsonl", help="Optional path for new task records (appends)")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    meter = AgentMeter(exporter=JSONLExporter(args.jsonl) if args.jsonl else None, strict_export=True)
    cases = [(json.dumps(asdict(e)), y) for e,y in dataset(args.seed, args.cases)]
    report = compare(FixtureModel(), cases, meter, args.budget)
    print(json.dumps({"warning": "synthetic evidence, artificial token/cost fixtures, no LLM calls",
                      "seed": args.seed, "cases": args.cases, "arms": report}, indent=2))


if __name__ == "__main__":
    main()
