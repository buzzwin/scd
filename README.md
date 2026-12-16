# Synthetic Consciousness Dynamics (SCD)

An experimental runtime for evaluating AI architectures inspired by attention, stillness, detachment, intuition, reflection and integration.

**Research question:** Can structured cognitive operations improve forecast quality and calibration at a comparable computational budget?

SCD is a functional analogy, not a claim that an AI is conscious or can access future information. Its first application is forecasting payment-system incidents within a 15-minute horizon.

## Quick start (Python 3.11+)

```sh
python -m scd.benchmark --seed 707 --cases 200
python -m unittest discover -s tests -v
```

No API key or third-party dependencies are needed for the synthetic smoke benchmark. It uses hand-coded forecast rules, not LLMs, and does not demonstrate performance on actual banking data.

For an actual language-model comparison, provide a model adapter implementing the interface in `scd/runtime.py`. The runtime supports a single forecast, a conventional research/review pipeline, and SCD roles. All arms share identical evidence and an output-token allowance; actual input/output tokens and latency should be recorded by the adapter. Equal output allowances are not equal total compute.

See [research protocol](docs/RESEARCH.md) and [architecture](docs/ARCHITECTURE.md).

## Roadmap

- V0.1: reproducible synthetic benchmark and role orchestration scaffold.
- V0.2: real model adapters, sealed telemetry replay, ablation and budget accounting.
- V0.3: calibrated abstention and prospective incident forecasting.
- V0.4: optional consent-based human comparison using matched tasks.

Apache-2.0 license.

## AgentMeter integration

SCD now integrates [AgentMeter](https://github.com/buzzwin/agentmeter) directly, with one task per forecast and shared trace IDs across competing arms. It records model calls, tokens, measured or estimated costs (basis tagged in event names), latency and completion/failure. A well-formed forecast is a completed task, not proof of prediction accuracy.

```sh
python -m pip install -r requirements-metering.txt
python -m scd.metered_demo --cases 10 --jsonl /tmp/scd-meter.jsonl
python -m unittest discover -s tests -v
```

The metered demo uses fixed artificial usage and charges; no LLM keys, provider calls, or real spending are involved. For live usage implement `UsageModel.complete` in `scd/metering.py` using provider-reported token counts and explicit USD costs. No live provider adapter is included yet. See [metering details](docs/METERING.md).
