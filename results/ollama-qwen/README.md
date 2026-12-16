# Local Ollama smoke test

Ollama 0.40.22 on Apple silicon, qwen2.5:1.5b Q4_K_M, model digest
`65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`.

The [one-case pilot](pilot.jsonl) on f0ab92e failed JSON parsing in all
three arms. The [four-case run](benchmark.jsonl) repeats that case and
adds three more after enabling a final-stage schema, requesting a concise
rationale and setting Ollama temperature to zero. Keep the two runs separate.
The pilot warmed the model. Each case ran single, multi and SCD in that
order, so cache reuse and order may affect latency.

From the repository root with Ollama running and the model installed, run

```sh
SCD_MODEL=qwen2.5:1.5b SCD_INPUT_USD_PER_M=0 SCD_OUTPUT_USD_PER_M=0 \
python -m scd.experiment --provider ollama --budget 896 --seed 707 --cases 4 --output rerun.jsonl
```

The seed controls the synthetic dataset. Four cases cannot establish
calibration or real-world predictive superiority. Token counts are totals
across stages and cases. Latency is mean wall time per attempt. Cost covers
incremental API fees only, excluding energy and hardware. Scores use valid
forecasts only. ECE uses ten bins.

| Arm | Accuracy | Brier | ECE | Input | Output | USD/valid | Seconds | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 75.0% | 0.1242 | 0.2682 | 807 | 184 | 0 | 0.59 | 0/4 |
| multi | 25.0% | 0.6419 | 0.7331 | 6593 | 2046 | 0 | 6.14 | 0/4 |
| scd | 75.0% | 0.2500 | 0.2525 | 12708 | 1979 | 0 | 6.24 | 0/4 |
