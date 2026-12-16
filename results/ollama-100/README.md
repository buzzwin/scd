# Ollama on 100 synthetic payment-outage cases

[Raw attempts and summary](ollama-100.jsonl) · [Intervals and paired differences](intervals.json)

There were 18 positive outcomes and 82 negatives. Predicting zero probability
throughout would have scored 82% accuracy and 0.180 Brier on the full set.
All three architectures performed poorly against that simple reference.
Single-agent had the best point estimates, but every pairwise 95% interval
for accuracy, Brier and ECE included zero. These synthetic data provide
no evidence of real-world predictive superiority.

| Architecture | Valid | Accuracy | Brier | 10-bin ECE |
|---|---:|---:|---:|---:|
| Single | 100 | 39% [30, 49] | .499 [.420, .576] | .552 [.471, .639] |
| Multi | 100 | 36% [27, 46] | .528 [.445, .608] | .571 [.491, .665] |
| SCD | 98 | 35.7% [26.3, 45.4] | .587 [.499, .675] | .609 [.517, .701] |

Accuracy uses a 0.5 threshold. Lower Brier and expected calibration error
are better. Brackets show pointwise 95% percentile intervals from 10,000
paired case bootstrap draws (seed 707). Each draw uses the same case indices
across arms and recomputes each arm's valid-only metrics, including bin
frequencies. These intervals reflect case sampling, excluding variation
across models, hardware or repeated runs. ECE can be biased with small bins.

Two SCD JSON parsing failures were retained without retry. Charging each
failure a squared error of 1 raises SCD Brier to .595. Restricting all
arms to the same 98 valid cases yields accuracy of 38.8%, 35.7%, 35.7%
and Brier of .499, .528, .587 respectively.

## Computational efficiency

| Architecture | Calls | Total input | Total output | Mean tokens [95% CI] | Mean seconds [95% CI] |
|---|---:|---:|---:|---:|---:|
| Single | 100 | 20,221 | 3,706 | 239 [238, 241] | 0.438 [0.424, 0.453] |
| Multi | 400 | 156,898 | 47,538 | 2,044 [1,976, 2,113] | 5.443 [5.144, 5.738] |
| SCD | 700 | 321,159 | 56,621 | 3,778 [3,700, 3,859] | 6.722 [6.488, 6.964] |

Means include all 100 attempts per arm. Token counts combine input and
output as a workload measure. The identical output allowance leaves input
costs unequal. SCD averaged 15.8 times the tokens and 15.3 times the
latency of single-agent. The local API fee per valid forecast was USD 0
for all arms. Energy and hardware costs were excluded.

## Replay

Source e7da3df, Ollama 0.40.22 on Apple silicon, Qwen2.5 1.5B Q4_K_M
digest `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`.
The model was preloaded. Temperature was zero. The fixed single, multi,
SCD order may affect caching and timing. Seed 707 repeats the earlier
four synthetic cases as the first four of this run.

From the repository root with the model installed and Ollama running:

```sh
SCD_MODEL=qwen2.5:1.5b SCD_INPUT_USD_PER_M=0 SCD_OUTPUT_USD_PER_M=0 \
python -m scd.experiment --provider ollama --budget 896 --seed 707 --cases 100 --output rerun.jsonl
python scripts/intervals.py results/ollama-100/ollama-100.jsonl > replay.json
```

The second command reanalyzes the saved run without making model calls.
