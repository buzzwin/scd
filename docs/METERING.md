# SCD × AgentMeter

AgentMeter v0.2.0 is an optional dependency. Existing unmetered runs still work without it.

## Contract

Implement `UsageModel.complete(instruction, context, max_output_tokens) -> Completion`.
Report actual model identifier, provider token counters (including reasoning tokens when counted in output), and explicit Decimal USD cost. Mark the cost basis as measured or estimated. Never silently substitute zero for unknown charges. Zero is appropriate only for a genuinely zero known charge; local hardware cost is not included unless explicitly measured separately.

Use `run_metered` for one arm, or `compare` for a sequence of (sealed evidence, binary outcome) pairs. Labels are never passed into the model. Both use the existing orchestration unchanged.

The AgentMeter task is one accepted forecast. Model event names identify role, actual model, and cost basis; costs are recorded once via model_call. All arms share a trace per case. No prompt, evidence, response, or exception message is included in meter exports. AgentMeter counts only reported calls; if a provider fails without usage, the attempt fails, an unreported_model_usage marker is emitted, and the cost-per-valid-forecast result is withheld. Recorded totals then represent only known costs, not the actual total. Adapter-level hidden retries are not metered; disable them or explicitly instrument them before production benchmarking.

## Evaluation

Report forecast coverage, conditional Brier score, failure-penalized Brier score (failed forecasts receive error 1), completed/failed tasks, input/output tokens, average calls and latency, and cost per valid forecast. Valid means parseable and in range, not accurate. Equal output allowances do not establish equal compute: actual usage and costs must be compared. Do not use cost per successful task as a substitute for predictive accuracy.

The smoke demo uses a fixed 0.15 forecast and artificial costs/counters. It validates the integration only; it does not test performance of AI or establish SCD benefits.
