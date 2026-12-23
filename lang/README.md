# Real-world language understanding (lang_v1)

Multiple-choice items cut automatically from the fresh documents of [`../fresh_text`](../fresh_text), all published after the
training data of every model compared. No language model writes or checks an item: each one comes from a real document, and the
correct option is the document's own text. English and Chinese.

| Task | Question | Wrong options | Headline choice |
|---|---|---|---|
| next_para | which paragraph really comes next? | two later paragraphs of the same document and one paragraph of the most similar other document | pmi |
| sent_order | is this the original sentence order? | the same paragraph with one pair of neighbouring sentences swapped (the same characters) | raw |
| consistency | a later sentence that repeats a number stated earlier | the same sentence with that number replaced by other numbers of the same length from the document | raw |
| qa_match | which answer was written for this question? (StackExchange) | answers written for the three most similar questions of the same site | pmi |
| title_match | which title belongs to this text? | titles of the three most similar documents of the same kind | pmi |

[`lang_score.py`](lang_score.py) scores each option by its log-probability after the context. Only the tokens after the common prefix
count, so the score does not depend on the tokenizer. Three choices are computed:

- **raw**: the highest total log-probability.
- **per_byte**: the highest log-probability per byte.
- **pmi**: total log-probability minus the log-probability after a short task cue alone. This is how much the context raises the
  option.

The headline choice of each task was fixed before any model was compared: raw where the options have nearly the same characters, pmi
where they are different texts.

The first version used random distractors, and they were too easy (a 0.5B model chose the right title 95 % of the time). The
distractors are now the most similar documents, and the order task swaps only neighbouring sentences.

## Results (base models, BF16, 17,824 items, accuracy %)

| Model | consistency | next_para | qa_match | sent_order | title_match | mean |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Base | **84.7** | **55.0** | **96.6** | **78.1** | 91.5 | **81.2** |
| **Odyssey 15B** (step-37,500 average, in training) | 82.4 | 54.1 | 96.2 | 75.7 | 91.4 | 80.0 |
| Saga 7B | 83.1 | 53.3 | 96.0 | 76.1 | 90.3 | 79.8 |
| Qwen3-1.7B-Base | 82.0 | 54.0 | 95.3 | 75.2 | 91.3 | 79.6 |
| Qwen3-0.6B-Base | 81.3 | 53.6 | 95.2 | 71.4 | **92.0** | 78.7 |
| Canto 3.3B | 79.6 | 52.0 | 94.9 | 71.0 | 91.1 | 77.7 |
| Verse 1B | 77.7 | 49.8 | 94.0 | 66.2 | 88.5 | 75.2 |
| Note 0.5B | 76.5 | 49.9 | 91.7 | 60.2 | 86.3 | 72.9 |

Chance is 25 % on every task. The spread between models is small: on a single task, differences of under about one point are within noise.

## Run it

```bash
python gen_lang.py ../fresh_text/data items 20261222     # fresh documents -> items (needs a fresh-text set; ours is private)
python lang_score.py --hf Qwen/Qwen3-1.7B-Base --data items --out results/q3_17
```
