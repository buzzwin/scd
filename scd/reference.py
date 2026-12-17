"""Shared historical context for synthetic experiments only."""
from .benchmark import dataset


def reference(test_seed):
    # random.Random uses the absolute value of integer seeds.
    seed = 2026 if abs(test_seed) != 2026 else 2027
    history = list(dataset(seed, 10000))
    rate = sum(y for _, y in history) / len(history)
    rates = {}
    for field in ("cpu", "errors", "auth_latency", "db_pool"):
        groups = [[], []]
        for e, y in history:
            groups[int(getattr(e, field) >= .5)].append(y)
        rates[field] = [round(sum(g) / len(g), 3) for g in groups]
    return dict(seed=seed, cases=len(history), rate=rate, marginal_rates=rates)


class SyntheticModel:
    def __init__(self, provider, ref):
        self.provider = provider
        rates = ", ".join(f"{k} {low}/{high}" for k, (low, high) in ref["marginal_rates"].items())
        self.prefix = (
            "Synthetic snapshot. All inputs are normalized levels from 0 to 1, "
            "not outage probabilities or percentages. benign_alerts is noise. "
            f"Historical outage probability across {ref['cases']} separate cases: {ref['rate']}. "
            f"Historical outage probabilities for each level below 0.5 / at least 0.5: {rates}. "
            "These marginal rates do not add. Start at the historical base rate and "
            "adjust for evidence. Estimate the chance of an outage, not confidence in "
            "your answer. Keep notes under 35 words. Do not invent timestamps or IDs. "
        )

    def complete(self, instruction, context, max_output_tokens):
        return self.provider.complete(self.prefix + instruction, context, max_output_tokens)
