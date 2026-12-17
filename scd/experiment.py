"""Run paired payment-outage forecasts and save a new JSONL experiment."""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from agentmeter import AgentMeter

from .benchmark import dataset
from .metering import compare
from .providers import OpenAI, Ollama
from .runtime import ABLATIONS, PLANS, limits
from .reference import SyntheticModel, reference


def cases_for(args):
    if args.input is None:
        return [(json.dumps(asdict(e), sort_keys=True), y)
                for e, y in dataset(args.seed, args.cases)]
    cases = []
    for line in args.input.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        e, y = row["evidence"], row["outcome"]
        if not isinstance(e, str) or not e.strip() or type(y) is not int or y not in (0, 1):
            raise ValueError("Invalid case")
        cases.append((e, y))
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openai", "ollama"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path)
    source.add_argument("--cases", type=int, default=1)
    parser.add_argument("--seed", type=int, default=707)
    parser.add_argument("--budget", type=int, default=1400)
    parser.add_argument("--ablate", action="store_true", help="full SCD and seven single-stage removals")
    args = parser.parse_args(argv)
    plans = ABLATIONS if args.ablate else PLANS
    if args.budget < 64 * max(map(len, PLANS.values())):
        parser.error("budget must allow 64 tokens per stage")
    try:
        provider = (OpenAI if args.provider == "openai" else Ollama)()
    except ValueError as exc:
        parser.error(str(exc))
    try:
        cases = cases_for(args)
    except (ValueError, TypeError, KeyError, OSError):
        parser.error("Invalid or unreadable input JSONL")
    if not cases:
        parser.error("At least one case required")

    ref = reference(args.seed) if args.input is None else None
    model = SyntheticModel(provider, ref) if ref else provider
    run_id = uuid4().hex
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    with args.output.open("x", encoding="utf8") as stream:
        def write(kind, **fields):
            print(json.dumps(dict(run_id=run_id, kind=kind, **fields)), file=stream, flush=True)

        write("config", reference=ref, schema=1, source_sha256=digest.hexdigest(), provider=args.provider,
              model=provider.model, input_usd_per_m=str(provider.input_rate),
              output_usd_per_m=str(provider.output_rate), budget=args.budget, plans=plans,
              caps={arm: limits(arm, args.budget) for arm in plans},
              synthetic=args.input is None, seed=None if args.input else args.seed,
              cases=len(cases), dataset_sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest())

        def save(index, arm, attempt, outcome):
            write("attempt", case=index, arm=arm, outcome=outcome,
                  probability=attempt.forecast.probability if attempt.forecast else None,
                  error_type=attempt.error_type, usage_complete=attempt.usage_complete,
                  agentmeter=attempt.record.to_dict())

        report = compare(model, cases, AgentMeter(), args.budget, on_attempt=save, plans=plans)
        write("summary", arms=report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
