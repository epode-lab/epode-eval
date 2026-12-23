# Fluid reasoning without world knowledge (fluid_v2)

Ten families of reasoning items whose rules are all stated inside the prompt. Names are made up and numbers are random, so a model
cannot answer from memory and a larger training corpus helps only if the model has really learned to reason. Items come from a seed:
more items and harder levels can be produced at any time.

| Family | Task | Levels 1 → 5 |
|---|---|---|
| induct | infer a hidden list operation from 2 / 4 / 8 examples and apply it (an in-context learning curve) | number of examples |
| bind | follow "the X of Y is Z" links between made-up entities | 1, 1, 2, 3, 4 hops; level 2 adds unrelated links |
| track | who holds what after swaps | 1, 2, 3, 5, 8 swaps among 3–5 people |
| arith | operators defined in the prompt | plain sum modulo m, then 1–3 nested operators |
| translate | a phrase through a made-up word table | levels 4–5 chain two tables |
| code | output of a small Python program with random variable names | program size |
| order | ranks from pairwise comparisons | 3, 4, 5, 6, 8 people |
| seq | next term of a number sequence | rule complexity |
| table | look-up, join, count and arg-max over a small table | operations |
| rules | apply written steps to a number | 1, 2, 3, 5, 7 steps |

200 items per family and level (10,000 in all), four options each. The wrong options are near misses: neighbouring ranks, a
translation one word off, an intermediate result, a close number. Every family except induct starts with two solved examples of the
same level, so the format is learned in context.

**Scoring does not depend on the tokenizer.** [`fluid_score.py`](fluid_score.py) compares the log-probability of each whole answer
string after the prompt. Only the tokens after the common prefix of `tokenize(prompt)` and `tokenize(prompt + answer)` count, so every
model scores the same characters.

- **score** is the chance-corrected accuracy `(acc - 0.25) / 0.75`: 0 = guessing, 1 = all correct.
- **blind**: the same choice with only the answer cue line and no task. It stays near 25 % for every model, so the answer strings do
  not give the answer away.
- **level reached**: the highest level, in a row, with at least 62.5 % calibrated accuracy.

## Results (base models, BF16)

| Model | Active / total parameters | score | accuracy | blind | mean level reached |
|---|---|---:|---:|---:|---:|
| Qwen3-14B-Base | 14.8B dense | **0.637** | 72.7 % | 23.0 % | 2.9 |
| Qwen3-30B-A3B-Base | 3.3B / 30.5B | 0.621 | 71.6 % | 23.3 % | 3.0 |
| Qwen3-8B-Base | 8.2B dense | 0.595 | 69.7 % | 23.1 % | 2.9 |
| Qwen3-4B-Base | 4.0B dense | 0.570 | 67.7 % | 23.5 % | 2.9 |
| Qwen3-1.7B-Base | 1.7B dense | 0.445 | 58.3 % | 23.2 % | 2.0 |
| Saga 7B | 1.39B / 6.93B | 0.402 | 55.2 % | 23.5 % | 1.9 |
| OLMo-2-1124-7B | 7.3B dense | 0.388 | 54.1 % | 22.7 % | 1.6 |
| **Odyssey 15B** (step-37,250 average, in training) | 1.87B / 15.1B | 0.357 | 51.8 % | 23.7 % | 1.7 |
| Qwen1.5-MoE-A2.7B | 2.7B / 14.3B | 0.356 | 51.7 % | 23.9 % | 1.8 |
| Qwen3-0.6B-Base | 0.6B dense | 0.350 | 51.2 % | 22.5 % | 1.4 |
| DeepSeek-V2-Lite | 2.4B / 15.7B | 0.347 | 51.0 % | 23.4 % | 1.7 |
| OLMoE-1B-7B-0125 | 1.3B / 6.9B | 0.234 | 42.6 % | 24.5 % | 1.0 |
| Canto 3.3B | dense | 0.207 | 40.5 % | 22.9 % | 0.8 |
| Verse 1B | dense | 0.164 | 37.3 % | 23.1 % | 0.4 |
| Note 0.5B | dense | 0.091 | 31.8 % | 24.3 % | 0.4 |

Qwen3 models take the top three places in every family. Odyssey's best families are sequences (0.70), made-up translation tables
(0.60) and in-context induction (0.55). State tracking is the hardest family: Odyssey is at chance at every level, and even
Qwen3-14B-Base falls from 96.5 % at one swap to about chance from three swaps on.

## Run it

```bash
python gen_fluid.py data 200 20261222            # OUT_DIR, items per family and level, seed (a new seed gives a new item set)
python fluid_score.py --hf Qwen/Qwen3-1.7B-Base --data data --out results/q3_17
```
