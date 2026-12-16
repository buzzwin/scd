# Architecture

A sealed pre-cutoff evidence snapshot feeds three independent arms using the same underlying model. Each returns a probability and auditable rationale. The evaluator alone has access to later incident labels.

| Role | Operation |
|---|---|
| Observer | Record evidence and provenance |
| Attention | Prioritize relevant signals |
| Stillness | Suppress noise and duplication |
| Detachment | Challenge preferred conclusions |
| Intuition | Explore alternative hypotheses |
| Reflection | Check evidence and competing hypotheses |
| Integration | Synthesize a forecast |

V0.1 implements these roles as bounded text-processing stages, not separate model instances or validated consciousness measurements. A future implementation will enforce structured evidence pruning, immutable provenance, actual token/latency accounting and isolated model contexts. Abstention should be evaluated with coverage and proper scoring, not used to hide errors.
