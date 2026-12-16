# Research protocol

## A testable question
Does SCD improve probabilistic incident forecasts beyond a single LLM and a conventional multi-stage LLM, under comparable compute and identical information?

The inspiration comes from contemplative practices of attention, stillness and non-attachment. This is a computational analogy, not a physical or spiritual theory of consciousness.

## Primary experiment
Replay timestamped payment telemetry, using only information available at the cutoff. Predict whether a prespecified payment outage begins within the next 15 minutes. Freeze labels, splits, metrics and prompts before test evaluation; split by time and incident to prevent leakage. Use public/synthetic data until suitable authorized, de-identified telemetry is available.

Compare a historical base rate, single-agent baseline, conventional pipeline, and SCD. Use the same model, evidence and output allowance across LLM arms; log all input and output tokens, latency, retries and cost. Compare matched actual compute in secondary analysis. Evaluate Brier score and log loss as primary proper scoring rules; report calibration, precision/recall at prespecified thresholds, false alarms and lead time. Use paired uncertainty intervals clustered by incident. Include ablations and publish misses. Avoid tuning on the final test set.

## Interpretation
The null is no improvement over the matched baseline. The synthetic smoke benchmark intentionally includes a known interaction; it only tests the harness and is not independent evidence for SCD. No finding from this benchmark can establish precognition or subjective experience.
