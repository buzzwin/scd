"""Synthetic smoke benchmark. Not evidence of real-world predictive superiority."""
import argparse
import json
import math
import random
from dataclasses import dataclass

@dataclass(frozen=True)
class Evidence:
    cpu: float
    auth_latency: float
    db_pool: float
    errors: float
    benign_alerts: float

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def dataset(seed, cases):
    rng = random.Random(seed)
    for _ in range(cases):
        e = Evidence(*(rng.random() for _ in range(5)))
        # Labels are deliberately generated from a known synthetic relationship.
        p = sigmoid(-4 + 2*e.errors + 3*e.auth_latency*e.db_pool + e.cpu)
        yield e, int(rng.random() < p)

def forecasts(e):
    # Fixed illustrative rules. No training, LLM calls or selected test tuning.
    return {
        "base_rate": 0.15,
        "single": sigmoid(-3 + 2*e.errors + 2*e.cpu + e.benign_alerts),
        "multi": sigmoid(-3.5 + 2*e.errors + e.cpu + e.auth_latency + e.db_pool),
        "scd": sigmoid(-3.5 + 2*e.errors + e.cpu + 2*e.auth_latency*e.db_pool),
    }

def evaluate(seed=707, cases=200):
    if cases < 1:
        raise ValueError("cases must be positive")
    records = list(dataset(seed, cases))
    results = {}
    for arm in forecasts(records[0][0]):
        pairs = [(forecasts(e)[arm], y) for e,y in records]
        brier = sum((p-y)**2 for p,y in pairs)/cases
        loss = -sum(y*math.log(p)+(1-y)*math.log1p(-p) for p,y in pairs)/cases
        results[arm] = {"brier": round(brier, 6), "log_loss": round(loss, 6)}
    return {"dataset": "synthetic; hand-coded rules only", "seed": seed,
            "cases": cases, "positives": sum(y for _,y in records), "results": results}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=707)
    parser.add_argument("--cases", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.seed, args.cases), indent=2))

if __name__ == "__main__":
    main()
