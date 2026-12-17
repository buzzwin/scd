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

Use `python -m scd.experiment` for language-model comparisons. The runtime supports a single forecast, a conventional research/review pipeline, and SCD roles. All arms share identical evidence and an output-token allowance; actual input/output tokens and latency should be recorded by the adapter. Equal output allowances are not equal total compute.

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

The metered demo uses fixed artificial usage and charges; no LLM keys, provider calls, or real spending are involved. See [metering details](docs/METERING.md).

## Paired model experiments

Install requirements-metering.txt as above. Set environment variables from
[.env.example](.env.example) in your shell or secret manager. The CLI does
not load files automatically. Never commit secrets or put keys in command
arguments. For a locally installed Ollama model with zero incremental API
fees, an example is

```sh
export SCD_MODEL=llama3.2
export SCD_INPUT_USD_PER_M=0 SCD_OUTPUT_USD_PER_M=0
python -m scd.experiment --provider ollama --cases 2 --seed 707 --budget 1400 --output local.jsonl
```

For OpenAI, set OPENAI_API_KEY privately, change SCD_MODEL to a Chat
Completions model and replace **both** rates with applicable USD prices per
million tokens before running with `--provider openai` and a new output path.
OpenAI sends evidence and stage outputs off-machine and can incur charges.
Use only approved data. Ollama targets 127.0.0.1 port 11434. Choose a local
model for private runs. Each case makes up to 12 requests with a 120-second
socket timeout and no retries.

Costs are estimates using provider input and output counts times flat rates
divided by one million. They exclude caching discounts, tier changes and
hardware costs. Missing counters fail the attempt. When usage is incomplete,
AgentMeter totals and ratios reflect known charges only. Use the top-level
cost per valid forecast, which includes failed attempts and is null when
usage is missing or no forecasts succeeded.

Replace `--cases 2` with `--input sealed.jsonl` for one case per line like

```json
{"evidence":"12:00 UTC, payment errors rose from 1% to 4%","outcome":1}
```

Supply only pre-cutoff observations. Outcome 1 means an outage within the
next 15 minutes. Keep labels out of evidence. Without a file, the seed
controls synthetic data only. Synthetic runs cannot establish real-world
predictive superiority.

All arms use one configured model and split the same output cap across
1, 4 and 7 calls respectively. Inputs, actual compute and latency vary.
Compare recorded usage and check returned model IDs for alias changes.
Pin model versions and retain the code and ordered dataset for replay.
Provider sampling can vary across runs.

Each new JSONL starts with configuration and SHA-256 fingerprints of the
package source and cases. Flushed attempt rows include zero-based case index,
label, probability or failure, and AgentMeter traces with timings. Protect
these files as sensitive. A final summary marks completion. Accuracy uses
p >= 0.5 for positive predictions. Brier averages squared probability error.
ECE weights absolute differences between mean probability and observed
frequency by bin share across ten equal-width bins (1 lands in the last).
These metrics use valid forecasts only. Check coverage, failure counts and
failure-penalized Brier alongside them.

Ollama runs at temperature zero and applies a JSON schema to the final
forecast only. See the [local smoke test](results/ollama-qwen/README.md)
for a recorded comparison, including the initial parsing failures.

### Confidence intervals for a completed experiment

```sh
python scripts/intervals.py local.jsonl --draws 10000 --seed 707 > intervals.json
```

The analysis resamples case indices with replacement, keeping the arms
together. It recomputes each metric and each signed pairwise difference
on every draw. The 2.5th and 97.5th percentiles give pointwise 95% bootstrap
intervals. The analysis seed controls resampling only. The JSON includes
the original summary, sample size and number of positive cases.

Accuracy, Brier and ten-bin expected calibration error (ECE) use each
arm's valid predictions. If coverage differs, their differences can reflect
which cases succeeded. Time and combined input/output tokens are means over
all attempts. Missing usage suppresses token estimates. Intervals are null
if any draw lacks a defined value. Small samples and sparsely filled bins
can make ECE estimates and bootstrap intervals unreliable.

See the [100-case Ollama comparison](results/ollama-100/README.md).

### Synthetic reference and paired reruns

Synthetic model runs now include historical context from 10,000 independent
synthetic observations (seed 2026, or 2027 if the test seed has absolute
value 2026). Each stage sees the same overall event rate, normalized feature
definitions, and marginal rates below and above the midpoint of each signal.
The simulator identifies benign alerts as noise. None of this historical
context is supplied to external `--input` runs. Predictions are raw model
outputs. The final stage in multi-stage runs receives up to 64 tokens
reallocated from the shared budget to help finish its JSON.

To compare a new synthetic run with a previous one using matching cases,
model, provider, plans and budget, from the repository root run

```sh
python -m scripts.compare_runs results/ollama-100/ollama-100.jsonl rerun.jsonl > comparison.json
```

Differences are rerun minus previous. Bootstrap draws preserve case pairing.
Each run's headline scores use its own valid forecasts. The report also
scores the subset valid on both runs and includes zero-risk and constant
historical-risk baselines.

### SCD stage ablations

Pass `--ablate` to run full SCD and seven variants, each omitting one
stage. This replaces the default three arms. The budget specifies full
SCD's total output allowance. Surviving roles keep their existing caps.
Removing integration moves only the output-format requirement to reflection.
Each JSONL config includes the actual role sequences and per-role caps.

See the [25-case live comparison](results/ablation-25/README.md) for the
commands, paired uncertainty intervals and limitations.
