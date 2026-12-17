"""Compute paired case-bootstrap intervals from a completed SCD JSONL run."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
import random


def read_run(lines):
    config, *attempts, summary = map(json.loads, lines)
    if config["kind"] != "config" or summary["kind"] != "summary":
        raise ValueError("Expected a complete experiment")
    arms = list(config["plans"])
    cases = [{} for _ in range(config["cases"])]
    if not cases or summary["run_id"] != config["run_id"] or set(arms) != set(summary["arms"]):
        raise ValueError("Inconsistent run")
    for row in attempts:
        i, arm = row["case"], row["arm"]
        if (row["kind"] != "attempt" or row["run_id"] != config["run_id"]
                or not 0 <= i < len(cases) or arm not in arms or arm in cases[i]):
            raise ValueError("Unexpected or duplicate attempt")
        p = row["probability"]
        if p is not None and (type(p) not in (int, float) or not 0 <= p <= 1):
            raise ValueError("Invalid probability")
        cases[i][arm] = row
    for case in cases:
        if len(case) != len(arms) or len({
            (r["outcome"], r["agentmeter"]["trace_id"]) for r in case.values()
        }) != 1:
            raise ValueError("Missing or mismatched paired observations")
    return config, cases, summary["arms"]


def scores(rows):
    valid = [(r["probability"], r["outcome"]) for r in rows if r["probability"] is not None]
    bins = [0.0] * 10
    for p, y in valid:
        bins[min(int(p * 10), 9)] += p - y
    n = len(valid)
    complete = all(r["usage_complete"] for r in rows)
    tokens = sum(e["input_tokens"] + e["output_tokens"]
                 for r in rows for e in r["agentmeter"]["events"] if e["kind"] == "model_call")
    return {
        "accuracy": sum((p >= .5) == y for p, y in valid) / n if n else None,
        "brier": sum((p - y)**2 for p, y in valid) / n if n else None,
        "ece_10": sum(map(abs, bins)) / n if n else None,
        "tokens_per_attempt": tokens / len(rows) if complete else None,
        "seconds_per_attempt": sum(r["agentmeter"]["latency_seconds"] for r in rows) / len(rows),
    }


def estimates(sample, arms):
    values = {arm: scores([case[arm] for case in sample]) for arm in arms}
    for a, b in combinations(arms, 2):
        difference = {}
        for key, x in values[a].items():
            y = values[b][key]
            difference[key] = x - y if x is not None and y is not None else None
        values[f"{a} minus {b}"] = difference
    return values


def percentile(ordered, q):
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    return ordered[lo] + (pos - lo) * (ordered[math.ceil(pos)] - ordered[lo])


def analyze(lines, draws=10000, seed=707):
    if draws < 1:
        raise ValueError("Positive draw count required")
    config, cases, summary = read_run(lines)
    arms = list(config["plans"])
    results = bootstrap(cases, arms, draws, seed)
    common = [case for case in cases if all(r["probability"] is not None for r in case.values())]
    shared = {arm: scores([case[arm] for case in common]) for arm in arms} if common else {}
    return dict(common_valid_cases=len(common), common_valid_scores=shared,
                run_id=config["run_id"], cases=len(cases), draws=draws, seed=seed,
                positives=sum(case[arms[0]]["outcome"] for case in cases),
                method="paired case percentile bootstrap", results=results, summary=summary)


def bootstrap(cases, arms, draws, seed):
    point = estimates(cases, arms)
    rng = random.Random(seed)
    samples = defaultdict(list)
    for _ in range(draws):
        # One index draw per case, shared by all architectures and metrics.
        sample = rng.choices(cases, k=len(cases))
        for name, metrics in estimates(sample, arms).items():
            for key, value in metrics.items():
                if value is not None:
                    samples[name, key].append(value)
    results = {}
    for name, metrics in point.items():
        results[name] = {}
        for key, value in metrics.items():
            ordered = sorted(samples[name, key])
            bounds = [percentile(ordered, q) for q in (.025, .975)] if len(ordered) == draws else None
            results[name][key] = {"estimate": value, "ci95": bounds}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=argparse.FileType("r", encoding="utf8"))
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=707)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.draws, args.seed), indent=2, allow_nan=False))
