"""AgentMeter instrumentation for SCD. No prompt or response text is exported."""
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol
from time import perf_counter
from uuid import uuid4

from agentmeter import AgentMeter, TaskRecord, aggregate
from .runtime import Forecast, PLANS, limits, run


@dataclass(frozen=True)
class Completion:
    """Provider adapter contract. Costs must be explicit USD, not guessed."""
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    cost_basis: str = "estimated"

    def __post_init__(self):
        if not isinstance(self.text, str) or not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("completion must include text and actual model ID")
        if any(type(v) is not int or v < 0 for v in (self.input_tokens, self.output_tokens)):
            raise ValueError("token counts must be nonnegative integers")
        if not isinstance(self.cost_usd, Decimal) or not self.cost_usd.is_finite() or self.cost_usd < 0:
            raise ValueError("cost_usd must be a finite nonnegative Decimal")
        if self.cost_basis not in ("measured", "estimated", "fixture"):
            raise ValueError("invalid cost basis")


class UsageModel(Protocol):
    def complete(self, instruction: str, context: str, max_output_tokens: int) -> Completion: ...


@dataclass(frozen=True)
class Attempt:
    forecast: Forecast | None
    record: TaskRecord
    usage_complete: bool
    error_type: str | None = None


def run_metered(model: UsageModel, arm: str, evidence: str, meter: AgentMeter,
                budget: int = 1400, trace_id: str | None = None) -> Attempt:
    """One metered forecast. Successful means well-formed, not necessarily correct."""
    if meter.currency != "USD":
        raise ValueError("SCD completion prices are in USD")
    roles = tuple(limits(arm, budget))
    task = meter.task(f"scd.{arm}", trace_id=trace_id or uuid4().hex)
    calls_started = calls_recorded = 0
    forecast = None
    error_type = None

    class Adapter:
        def complete(self, instruction, context, max_output_tokens):
            nonlocal calls_started, calls_recorded
            role = roles[calls_started]
            calls_started += 1
            started = perf_counter()
            completion = model.complete(instruction, context, max_output_tokens)
            # AgentMeter's model_call has no cost-basis field. Preserve the
            # basis and role in the event name; charge exactly once.
            task.model_call(f"{role}:{completion.model}:{completion.cost_basis}",
                            input_tokens=completion.input_tokens,
                            output_tokens=completion.output_tokens,
                            cost=completion.cost_usd,
                            duration_seconds=perf_counter() - started)
            calls_recorded += 1
            return completion.text

    with task:
        try:
            forecast = run(Adapter(), arm, evidence, budget)
            task.success()
        except Exception as exc:
            error_type = type(exc).__name__
            task.failure()
            if calls_started > calls_recorded:
                # Do not pretend an unreported failed provider call was free.
                # Zero-cost marker is not a measured model charge.
                task.tool_call("unreported_model_usage", cost=0)
    if task.export_error is not None:
        raise RuntimeError("AgentMeter export failed") from task.export_error
    return Attempt(forecast, task.record, calls_started == calls_recorded, error_type)


def compare(model: UsageModel, cases, meter: AgentMeter, budget: int = 1400, *, on_attempt=None, plans=PLANS):
    """Evaluate all arms against identical evidence, independently of labels."""
    rows = {arm: [] for arm in plans}
    for index, (evidence, outcome) in enumerate(cases):
        if type(outcome) is not int or outcome not in (0, 1):
            raise ValueError("outcome must be a binary integer")
        trace_id = uuid4().hex
        for arm in plans:
            attempt = run_metered(model, arm, evidence, meter, budget, trace_id)
            rows[arm].append((attempt, outcome))
            if on_attempt is not None:
                on_attempt(index, arm, attempt, outcome)
    report = {}
    for arm, attempts in rows.items():
        valid = [(a.forecast.probability, y) for a, y in attempts if a.forecast is not None]
        complete = all(a.usage_complete for a, _ in attempts)
        metrics = aggregate(a.record for a, _ in attempts).to_dict()
        n = len(attempts)
        squared_error = sum((p-y)**2 for p, y in valid)
        bins = [[] for _ in range(10)]
        for p, y in valid:
            bins[min(int(p * 10), 9)].append(p - y)
        report[arm] = {
            "accuracy_valid": sum((p >= .5) == y for p, y in valid)/len(valid) if valid else None,
            "ece_10_valid": sum(abs(sum(b)) for b in bins)/len(valid) if valid else None,
            "failures": n - len(valid),
            "agentmeter": metrics,
            "usage_complete": complete,
            "forecast_coverage": len(valid)/n if n else None,
            "brier_valid_forecasts": squared_error/len(valid) if valid else None,
            "brier_failure_penalty": (squared_error+n-len(valid))/n if n else None,
            "cost_per_valid_forecast_usd": metrics["cost_per_successful_task"] if complete else None,
        }
    return report
