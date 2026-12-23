# Frontier benchmarks

These are the hard, recent benchmarks used to compare frontier models. The script runs them against any chat model behind an OpenAI-compatible server. Decoding is greedy and zero-shot, and the model's own chat template is used.

```bash
python frontier/fetch.py data                      # HLE is gated: accept its terms on the Hub first
python frontier/run.py olympiad,aime,hle,simpleqa,lcb results/my_model --data data --url http://127.0.0.1:8000/v1 --model my-model
```

| task | set | scoring |
|---|---|---|
| `olympiad` | OlympiadBench, open-ended competition maths, English (674) | `\boxed{}` answer, `math_verify` |
| `aime` | AIME 2024 + 2025 (30 + 30) | `\boxed{}` integer, exact |
| `hle` | Humanity's Last Exam, text-only questions (2,158 of 2,500) | multiple choice: the stated letter. Exact-match answers: normalised string match, **approximate** (the official harness uses an LLM judge) |
| `simpleqa` | SimpleQA (4,326 short factual questions) | **approximate**: correct = the normalised gold answer appears in the reply; abstained = the reply declines; no LLM judge |
| `lcb` | LiveCodeBench release_v6, problems dated 2025-01-01 or later (182) | every public and private test, 6 s per test, each in its own process; stdin programs and LeetCode-style `Solution` methods |

Every task writes `TASK.json` (scores and sample sizes) and `TASK.samples.jsonl` (every reply, its prediction and its mark).

## Results: Odyssey chat (r003), 1.87B active parameters

Measured on 2026-12-23 with vLLM at BF16 on one GPU. The whole set takes about 4 minutes with 256 requests in flight.

| benchmark | score | notes |
|---|---|---|
| OlympiadBench (maths, en) | 12.46 | 49 of 674 replies had no `\boxed{}` |
| AIME 2024 / 2025 | 0.0 / 0.0 | |
| HLE, text-only | 5.47 | multiple choice 14.81 (513 items), close to chance |
| SimpleQA | 1.80 correct, 0.39 abstained | approximate grading |
| LiveCodeBench v6 (2025+) | 6.59 pass@1 | easy 20.0 (45), medium 5.45 (55), hard 0.0 (82) |
| BFCL v3, single-turn AST | 23.5 | `--tasks bfcl --full`, see the main README |

MuSR (multistep soft reasoning, 756 items, lm-eval `leaderboard_musr`, 0-shot, normalised accuracy) is a likelihood task, so it was run on the **base model** (step-38,750 ramp merge) instead: 35.85 overall, with murder mysteries 48.4, object placements 30.1 and team allocation 29.2. All three are close to chance (2, about 3 and 3 options).

Results are in [`results/odyssey_r003.json`](results/odyssey_r003.json).

What the numbers show:

- **Frontier maths, HLE and MuSR are at or near the floor** at this scale. AIME is 0 for both the base and the chat model. HLE multiple choice and MuSR are near chance.
- **OlympiadBench and LiveCodeBench easy problems still separate models.** These two are the frontier sets worth tracking from checkpoint to checkpoint.
- **SimpleQA measures memorised long-tail facts.** A 1.9B-active model gets few of them right and almost never abstains (0.39%), so it states a wrong answer instead of declining. That is a calibration target for post-training.
