# SCD stage ablation on 25 synthetic cases

[AgentMeter records](ablation.jsonl) · [Paired intervals and common-case scores](ablation-intervals.json)

Full SCD got 15 of 25 classifications right. Removing detachment got 14
right but yielded the lowest Brier and calibration error, using 23% fewer
tokens and 41% less time. On the 23 cases valid for all variants, removing
detachment still gave the lowest Brier (.271 versus .318 for full SCD)
and calibration error (.215 versus .304). This makes detachment the first
candidate for further testing. The data do not justify permanently dropping it.

| Removed stage | Valid | Accuracy | Brier | ECE | Tokens/attempt | Seconds/attempt | Brier change vs full [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 25 | 60% | .308 | .287 | 4,405 | 5.10 | — |
| Observer | 25 | 32% | .329 | .399 | 3,201 | 3.25 | +.021 [−.131, .171] |
| Attention | 24 | 50% | .287 | .313 | 3,869 | 4.97 | −.021 [−.163, .126] |
| Stillness | 25 | 52% | .329 | .372 | 3,802 | 4.57 | +.021 [−.107, .155] |
| Detachment | 25 | 56% | .264 | .231 | 3,394 | 3.01 | −.044 [−.184, .085] |
| Intuition | 25 | 52% | .342 | .349 | 3,589 | 3.78 | +.034 [−.001, .091] |
| Reflection | 25 | 52% | .340 | .331 | 3,607 | 3.82 | +.032 [−.003, .090] |
| Integration | 24 | 54.2% | .343 | .340 | 3,610 | 3.95 | +.035 [−.002, .094] |

Observer showed the strongest accuracy signal. Removing it lost 28 percentage
points (pointwise 95% interval −52 to −4). Removing stillness, intuition,
reflection or integration worsened all three predictive point estimates.
Removing attention lowered valid-only Brier but hurt accuracy and calibration.
Its Brier rises to .316 with a unit penalty for failure, above full SCD's .308.

Seven cases were positive. Always predicting zero gives 72% accuracy and
.280 Brier. The independent historical probability .178 gives 72% accuracy
and .212 Brier. No architecture beat that historical reference on either metric.

## Design and limitations

The first 25 cases of synthetic seed 707 match the completed cases in the
paused run 2b597a5ec9534911baf8450c7ae9fcfb. The 10,000-case reference
(seed 2026), model, prompts and full budget were retained. Full SCD was
run again for each case, followed by removals in table order. Of 25 full
probabilities, 20 exactly matched the earlier run and two crossed 0.5.
The earlier control scored 52% accuracy, .340 Brier and .331 ECE. Use the
contemporaneous control for the paired comparisons. Temperature zero
does not guarantee identical generations. Fixed ordering and caching can
affect timing.

Full SCD has six 119-token stages and a 182-token integration cap. Removing
a stage removes its allowance. Without integration, reflection outputs JSON
directly within 119 tokens, changing its task as well as shortening the
pipeline. On case 11 that variant failed JSON parsing. Without attention
case 21 failed validation (ValueError). No attempts were retried. The 1,225
local calls have complete usage. API fees were zero, excluding hardware
and energy. Means include failed attempts and combine input and output tokens.

Accuracy uses a 0.5 cutoff. Lower Brier and ten-bin expected calibration
error (ECE) are better. Scores use each arm's valid predictions. Confidence
intervals resample paired cases 10,000 times (seed 707). The table reverses
the JSON's full-minus-variant sign for readability. All Brier and ECE
differences include zero in their pointwise intervals. These intervals
exclude model rerun variability and have no multiple-comparison correction.
The small, previously examined synthetic sample is exploratory.

## Replay from repository root

Ollama on Apple silicon with preloaded Qwen2.5 1.5B Q4_K_M digest
`65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`.

```sh
SCD_MODEL=qwen2.5:1.5b SCD_INPUT_USD_PER_M=0 SCD_OUTPUT_USD_PER_M=0 \
python -m scd.experiment --provider ollama --ablate --cases 25 --seed 707 --budget 896 --output replay.jsonl
python scripts/intervals.py results/ablation-25/ablation.jsonl > intervals.json
```
