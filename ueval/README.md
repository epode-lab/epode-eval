# UEval: understanding without an answer format

8,160 likelihood items for base models, in English and Chinese. Every item is a context and 2–4 candidate continuations. Exactly one
continuation is correct by construction, and the model picks the one it gives the highest probability. There is no generation and no
answer format, and the score is deterministic. Items are generated with random names, numbers and objects, so there is nothing to
memorise. The two real-text families use only documents created after the training data of every model compared.

| Family | What it tests | Difficulty L1 → L4 |
|---|---|---|
| entity | world state after transfers and swaps | 2–5 people, 1–8 moves, distractor sentences at L4 |
| logic | quantifiers, negation, "only", two-step rules (yes / no, balanced) | rule depth |
| order | event order from before / after statements | 3–6 events |
| dialog | the next agent turn that uses the right information | distance, similar entities, changes mid-dialogue |
| persona | a later answer consistent with facts stated earlier | 2–5 facts, 0–6 filler turns |
| cohere | real fresh text: the true next sentence against an off-topic or repeated one | |
| natural | real fresh text: the true sentence against word-order corruptions | |
| math | multi-step arithmetic word problems with near-miss options | 1–4 steps |
| code | the output of a small generated Python program against outputs of one-edit mutants (all programs executed); English only | |

120 items per family, language and level; 68 scored cells. Each item stores the structured world it was built from, and
[`src/verify_ueval.py`](src/verify_ueval.py) recomputes every gold answer from it independently (0 failures:
[`data/verify_report.json`](data/verify_report.json)).

**Score**: the mean over the 68 cells of the chance-normalised accuracy `(acc - chance) / (1 - chance)`, so 0 = guessing and
100 = perfect. **p_gold** is the mean probability on the correct choice, normalised the same way; it moves before accuracy does. A blind
control scores the choices with the context removed.

## Results (base models, BF16, zero-shot)

| Model | UEval | p_gold | entity | logic | order | dialog | persona | cohere | math | code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-14B-Base | **72.2** | **64.7** | **26.5** | **95.8** | **66.5** | **98.5** | 78.9 | 61.4 | 64.4 | 43.5 |
| Qwen3-30B-A3B-Base | 66.0 | 59.1 | 13.0 | 80.0 | 47.7 | 96.9 | 63.9 | **62.4** | **70.4** | **54.0** |
| Qwen3-4B-Base | 64.3 | 56.8 | 13.9 | 76.9 | 51.3 | 89.4 | **79.9** | 61.4 | 55.1 | 36.4 |
| Qwen3-8B-Base | 52.5 | 47.5 | 9.4 | 41.0 | 23.4 | 93.9 | 71.9 | 51.0 | 37.4 | 37.8 |
| Qwen3-1.7B-Base | 50.3 | 42.6 | 3.9 | 51.0 | 24.9 | 74.9 | 57.9 | 58.6 | 41.2 | 29.9 |
| OLMo-2-1124-7B | 49.1 | 45.8 | 7.1 | 39.6 | 20.5 | 79.4 | 75.3 | 53.8 | 33.2 | 17.5 |
| Qwen1.5-MoE-A2.7B | 47.6 | 39.9 | 2.2 | 39.2 | 16.3 | 91.2 | 60.7 | 52.9 | 29.0 | 26.1 |
| DeepSeek-V2-Lite | 46.2 | 36.3 | 0.6 | 40.6 | 12.1 | 86.0 | 49.9 | 57.8 | 31.9 | 27.8 |
| Saga 7B | 45.3 | 36.5 | 4.9 | 36.9 | 12.5 | 72.2 | 60.4 | 57.2 | 29.9 | 22.7 |
| Qwen3-0.6B-Base | 43.2 | 35.9 | 1.0 | 36.9 | 11.2 | 64.0 | 60.3 | 56.5 | 27.5 | 20.4 |
| **Odyssey 15B** (step-38,000 average, in training) | 42.3 | 36.1 | 1.9 | 35.4 | 6.6 | 63.2 | 44.9 | 58.9 | 36.1 | 26.1 |
| OLMoE-1B-7B-0125 | 38.4 | 34.7 | -1.0 | 32.7 | 1.3 | 63.3 | 47.8 | 52.8 | 23.6 | 13.3 |
| Canto 3.3B | 36.0 | 30.9 | 2.5 | 20.8 | -3.2 | 61.0 | 48.6 | 51.4 | 17.6 | 15.5 |
| Verse 1B | 32.5 | 26.8 | -0.2 | 21.3 | -1.1 | 59.3 | 39.2 | 49.3 | 7.1 | 3.9 |
| Note 0.5B | 28.8 | 25.5 | -7.2 | 13.5 | -4.7 | 52.8 | 47.1 | 44.7 | 0.7 | -2.5 |

The natural family (true sentence against word-order corruptions) is at 99–100 for every model, so it no longer separates models; it
stays in as a sanity check. Entity tracking and event order are the hardest families; most models are near chance on them. Odyssey's blind control (choices
without the context) is 11.5, so part of its score on some cells comes from the choices alone; the reference runs did not include the
blind tasks.

## Run it

```bash
python src/build_tasks.py data/ueval_v1.jsonl tasks         # lm-eval 0.4 task files: tasks/lm_tasks, cells in tasks/data
lm_eval --model hf --model_args pretrained=Qwen/Qwen3-1.7B-Base,dtype=bfloat16 --include_path tasks/lm_tasks \
  --tasks ueval --num_fewshot 0 --output_path results/q3_17
python src/summarize_ueval.py tasks/data q3_17=results/q3_17/<model>/results_<time>.json
python src/gen_ueval.py new_items 7                          # a new item set from another seed
```
