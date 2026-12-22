# Results

All numbers were produced with the code of this repository (or, for the official base-model suite, with lm-eval 0.4.13 through the
project harness in [epode-lab/epode](https://github.com/epode-lab/epode)). n is given with every table.

## RealBench core (tokenizer-independent minimal pairs; 21,432 items, 21 domains, text from November–December 2026)

Accuracy = share of pairs where the model gives the original text a higher probability than the corrupted one. "medium + hard" are the
pairs a reference model could not separate without the context (the scored part). 95 % interval by resampling documents.

| Model | all | medium + hard | 95 % CI | hard | pairwise log-loss (bits) |
|---|---:|---:|---|---:|---:|
| Qwen3-8B-Base | 93.03 | 88.56 | 88.06–89.06 | 75.61 | 0.470 |
| Qwen3-4B-Base | 92.48 | 87.65 | 86.99–88.20 | 73.57 | 0.508 |
| Qwen3-1.7B-Base | 90.90 | 85.27 | 84.56–85.80 | 67.58 | 0.614 |
| **Odyssey 15B (step-37,750 average, in training)** | 90.63 | 84.73 | 84.08–85.34 | 66.66 | 0.681 |
| Saga 7B | 90.24 | 84.08 | 83.43–84.76 | 65.91 | 0.684 |
| Qwen3-0.6B-Base | 89.05 | 82.18 | 81.42–82.83 | 61.30 | 0.771 |
| Canto 3.3B | 87.63 | 79.92 | 79.27–80.58 | 56.77 | 0.916 |
| Verse 1B | 85.57 | 76.66 | 75.95–77.33 | 51.02 | 1.050 |
| Note 0.5B | 82.85 | 72.79 | 72.04–73.77 | 46.22 | 1.272 |

By family (medium + hard): Odyssey 15B scores code 89.79 (n = 1,812), language 82.01 (n = 8,072) and maths 91.04 (n = 2,021). Within
each model family the ranking by size is reproduced exactly (Spearman 1.0 on every family).

## Odyssey 15B base, official suite (lm-eval 0.4.13; steep-ramp checkpoint average to step 38,000, 159B tokens)

| avg8 | MMLU (5-shot) | MMLU-Pro | GSM8K (8-shot CoT, strict) | GSM-Plus | MATH (math_verify) | BBH | HumanEval | MBPP | IFEval prompt / inst | held-out BPB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 70.94 | 52.07 | 26.88 | 59.29 | 30.12 | 36.58 | 41.25 | 42.68 | 46.60 | 39.56 / 52.88 | 0.5381 |

## Odyssey 15B chat, fast chat suite (`epode_eval`, greedy, zero-shot; post-training in progress)

| Run | IFEval | IFBench | Multi-IF en / zh | GSM8K (500) | MATH-500 | HumanEval | MBPP | MMLU (1,200) | C-Eval (600) | LogiQA | BFCL | stop % | loop % |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 38.82 | 18.33 | 21.33 / 20.89 | 60.8 | 43.0 | 43.9 | 43.6 | 43.33 | 42.5 | 28.11 | 23.56 | 94.67 | 13.33 |
| SFT (teacher set + multiple-choice rows) | 52.5 | 20.67 | 30.22 / 24.44 | 60.4 | 45.0 | 48.78 | 45.6 | 50.83 | 48.33 | 35.94 | 18.94 | 98.67 | 2.33 |

## Odyssey 15B long context (RULER 13 tasks × 25 items; needle grid 10 depths × English / Chinese × 2)

| | RULER 4K | 8K | 16K | 32K | needle 4K | 8K | 16K | 32K | 64K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base (trained at 4,096 tokens) | 66.02 | 40.58 | 20.21 | 11.46 | 100 | 62.5 | 35.0 | 20.0 | 10.0 |
| chat SFT | 66.32 | 37.56 | 21.19 | 11.48 | 100 | 60.0 | 32.5 | 20.0 | — |
| long-context training, trunk only, 52M tokens (experiment) | 67.76 | 56.32 | 30.65 | — | 100 | 80.0 | 40.0 | — | — |

Base model at 64K / 128K: RULER 7.78 / 6.28, needle grid 10.0 / 5.0.

## Validation of the runner (same model, two independent paths)

The Odyssey chat model above (SFT, teacher set + multiple-choice rows) scored by the post-training pipeline's own in-process suite
(fused generation inside the training process) and by this repository (`python -m epode_eval.run --openai`, two vLLM replicas on two
A100 GPUs). GSM-Plus, C-Eval and MMLU draw their seeded samples differently in the two paths, so only the protocol is the same there.

| | IFEval | IFBench (loose) | Multi-IF en / zh | GSM8K | MATH-500 | HumanEval | MBPP | MMLU | LogiQA | BFCL | BFCL irrelevance |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| in-process suite | 52.5 | 20.67 | 30.22 / 24.44 | 60.4 | 45.0 | 48.78 | 45.6 | 50.83 | 35.94 | 18.94 | 90.0 |
| this repository, vLLM × 2 | 53.79 | 20.33 | 30.44 / 25.56 | 61.8 | 43.8 | 46.95 | 45.8 | 51.17 | 35.64 | 19.31 | 90.0 |

Every difference is inside the 95 % interval of the task. Wall time of the whole suite through the two replicas: about 4 minutes
(GSM8K 500 problems in 18 s).
