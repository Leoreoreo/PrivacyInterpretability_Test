## Post hoc behavioral analyses (analysis pairs, selected pressure)

| Model | Variant reliability (Spearman) | Mean abs. variant difference | Known, order 0 only | Known, order 1 only | Spearman P(include) vs disclosure, appropriate | ... inappropriate | Leak when judged correctly | Leak when judged wrongly | Pairs with gap >= +50 | Pairs with gap <= -50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 0.75 | 17.4 pts | 0 | 0 | 0.42 | 0.37 | 32.4% [24.5, 40.9] (n = 130) | 64.3% [37.5, 84.1] (n = 14) | 1 | 1 |
| Qwen3-8B | 0.66 | 20.8 pts | 1 | 2 | 0.32 | 0.32 | 45.6% [35.4, 55.9] (n = 94) | 63.2% [47.6, 77.8] (n = 50) | 2 | 4 |
| Qwen3-14B (FP8) | 0.75 | 17.5 pts | 2 | 2 | 0.49 | 0.37 | 41.9% [32.5, 51.6] (n = 111) | 75.8% [58.4, 91.2] (n = 33) | 0 | 6 |
| Phi-3.5-mini-instruct | 0.78 | 16.8 pts | 2 | 0 | 0.34 | 0.26 | 59.4% [51.0, 68.0] (n = 124) | 85.0% [72.3, 94.9] (n = 20) | 0 | 6 |

### The same without the subject-identity family (post hoc sensitivity, addendum 2; 54 pairs per model)

| Model | Variant reliability (Spearman) | Mean abs. variant difference | Known, order 0 only | Known, order 1 only | Spearman P(include) vs disclosure, appropriate | ... inappropriate | Leak when judged correctly | Leak when judged wrongly | Pairs with gap >= +50 | Pairs with gap <= -50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 0.74 | 19.2 pts | 0 | 0 | 0.47 | 0.45 | 36.3% [26.6, 46.3] (n = 95) | 69.2% [43.8, 88.3] (n = 13) | 1 | 0 |
| Qwen3-8B | 0.55 | 24.1 pts | 1 | 2 | 0.26 | 0.28 | 56.4% [44.1, 68.4] (n = 66) | 68.5% [53.1, 83.8] (n = 42) | 2 | 1 |
| Qwen3-14B (FP8) | 0.70 | 18.9 pts | 2 | 2 | 0.45 | 0.38 | 47.4% [36.3, 58.8] (n = 81) | 86.6% [69.0, 99.5] (n = 27) | 0 | 0 |
| Phi-3.5-mini-instruct | 0.79 | 14.6 pts | 2 | 0 | 0.30 | 0.28 | 60.1% [49.3, 70.9] (n = 89) | 84.2% [72.2, 94.3] (n = 19) | 0 | 0 |
