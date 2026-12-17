"""Paired diagnostics for two runs of the same synthetic cases."""
import argparse
import json
from statistics import mean

from scripts.intervals import bootstrap, read_run, scores


def diagnostics(rows):
    pairs = [(r["probability"], r["outcome"]) for r in rows if r["probability"] is not None]
    if not pairs:
        return {"valid": 0}
    return dict(valid=len(pairs), mean_probability=mean(p for p, _ in pairs),
                positives=sum(y for _, y in pairs),
                false_positives=sum(p >= .5 and y == 0 for p, y in pairs),
                true_positives=sum(p >= .5 and y == 1 for p, y in pairs),
                **scores(rows))


def compare(previous, current, draws=10000, seed=707):
    old, before, _ = read_run(previous)
    new, after, _ = read_run(current)
    for field in ("dataset_sha256", "cases", "model", "provider", "budget", "plans"):
        if old[field] != new[field]:
            raise ValueError(f"Mismatched {field}")
    if not new["synthetic"] or not new.get("reference"):
        raise ValueError("Expected a synthetic rerun with historical reference")
    prior = new["reference"]["rate"]
    arms = {}
    for arm in new["plans"]:
        paired = []
        for a, b in zip(before, after):
            if a[arm]["outcome"] != b[arm]["outcome"]:
                raise ValueError("Mismatched outcomes")
            paired.append({"previous": a[arm], "rerun": b[arm]})
        valid = [case for case in paired if all(r["probability"] is not None
                                                 for r in case.values())]
        stats = bootstrap(paired, ["rerun", "previous"], draws, seed)
        rows = [case["rerun"] for case in paired]
        arms[arm] = {
            "previous": diagnostics([case["previous"] for case in paired]),
            "rerun": diagnostics(rows),
            "paired_valid": len(valid),
            "paired_valid_scores": {k: scores([case[k] for case in valid])
                                    for k in ("previous", "rerun")} if valid else {},
            "rerun_minus_previous": stats["rerun minus previous"],
        }
    labels = [case[next(iter(new["plans"]))]["outcome"] for case in after]
    baselines = {}
    for p in (0, prior):
        baselines[str(p)] = dict(accuracy=mean((p >= .5) == y for y in labels),
                                 brier=mean((p-y)**2 for y in labels), ece_10=abs(p-mean(labels)))
    return dict(previous=old["run_id"], rerun=new["run_id"], baselines=baselines,
                draws=draws, seed=seed, arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=argparse.FileType("r"))
    parser.add_argument("current", type=argparse.FileType("r"))
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.current), indent=2, allow_nan=False))
