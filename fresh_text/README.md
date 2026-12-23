# Fresh-text bits per byte (world_v1)

How well does a base model predict real text that it cannot have seen? Every document here was **first published after the training
data of every model compared**, so the score measures generalisation, not memory. Bits are counted per UTF-8 byte, so models with
different tokenizers are scored on exactly the same quantity.

## The set

10,011 documents after cleaning, from 22 domains of open sources:

| Source | Domains |
|---|---|
| arXiv LaTeX bodies (CC BY / BY-SA / CC0 only) | maths, computer science, physics, statistics, quantitative biology, electrical engineering, economics and finance |
| StackExchange (question and best answer, 60 sites) | maths, science, technology, humanities, life, reasoning |
| GitHub repositories created after the cut-off (MIT / Apache-2.0 / BSD, 16 languages) | code |
| Europe PMC open-access articles | medicine and biology |
| US Federal Register | government and legal text |
| Wikipedia: new articles in English and Chinese, plus English articles created before 2018 as a memorisation control | encyclopaedia |
| The Conversation, Global Voices, NASA news; Hacker News threads (text only, no user names) | news, science news, discussion |

The rules that keep the set fair:

- **Freshness.** Every document was created after 2026-11-01 (code repositories and StackExchange questions after 2026-10-01). arXiv
  papers are dated by their identifier, not by the OAI record date, which is a version date: 78 papers first submitted earlier are left out.
- **No overlap with our training data.** [`leak_scan.py`](leak_scan.py) hashes every 25-token sequence of every document and streams
  the training shards. The 59 documents with more than 10 % of their sequences found in training data are left out.
- **The same text for every model.** [`world_fair.py`](world_fair.py) checks that every document fits one 4,096-token window for every
  tokenizer. It scores only the bytes that every model can score, leaving out the first 64 bytes of each document. It also reports
  paired document wins, so document difficulty cancels. Its headline leaves out the pre-2018 Wikipedia control.
- **Not published.** The document set is kept private so that it stays out of future training crawls. The scripts rebuild a set of the
  same design for any cut-off date.

## Metrics

[`world_score.py`](world_score.py) makes one teacher-forced pass per document: one start token, then 4,096-token windows that move by
2,048 tokens. Each token's statistics are spread over the bytes of its characters, so every summary is per byte:

- **bpb**: bits per byte (lower is better). The headline is the plain mean over domains, so large domains do not outweigh small ones.
- **top1 / top5**: share of bytes whose token was the model's first choice, or among its first five.
- **mrr**, **ent_bpb** (the model's own expected bits; `bpb - ent_bpb` is its calibration gap) and **wrong_conf** (top probability on
  bytes it got wrong: confident mistakes).

[`world_context.py`](world_context.py) reuses the per-byte arrays and asks how much a model **learns from the document in front of
it**:

- **Rare words** (6+ letters, in at most 3 of the 10,011 documents) are scored on their first occurrence and on later ones.
  `copy_gain = 1 - bpb_rep / bpb_first`.
- **Position**: bits per byte at bytes 0–500, 500–2,000, 2,000–6,000 and 6,000+ of the long documents.

## Results (base models, BF16, 9,874 documents after the exclusions)

| Model | Active / total parameters | Mean bpb over 22 domains | top-1 |
|---|---|---:|---:|
| Qwen3-14B-Base | 14.8B dense | **0.5991** | 0.530 |
| Qwen3-30B-A3B-Base | 3.3B / 30.5B | **0.5991** | 0.532 |
| Qwen3-8B-Base | 8.2B dense | 0.6218 | 0.525 |
| Qwen3-4B-Base | 4.0B dense | 0.6507 | 0.506 |
| DeepSeek-V2-Lite | 2.4B / 15.7B | 0.6611 | 0.498 |
| OLMo-2-1124-7B | 7.3B dense | 0.6791 | 0.492 |
| Qwen1.5-MoE-A2.7B | 2.7B / 14.3B | 0.6852 | 0.490 |
| Qwen3-1.7B-Base | 1.7B dense | 0.7010 | 0.486 |
| **Odyssey 15B** (step-37,250 average, in training) | 1.87B / 15.1B | 0.7058 | 0.473 |
| OLMoE-1B-7B-0125 | 1.3B / 6.9B | 0.7097 | 0.487 |
| Saga 7B | 1.39B / 6.93B | 0.7245 | 0.464 |
| Qwen3-0.6B-Base | 0.6B dense | 0.7763 | 0.450 |
| Canto 3.3B | dense | 0.7992 | 0.442 |
| Verse 1B | dense | 0.8703 | 0.422 |
| Note 0.5B | dense | 0.9476 | 0.395 |

Learning from the context (step-37,000 average for Odyssey; rare words that occur at least twice in a document):

| Model | Rare word, first occurrence (bpb) | Later occurrences (bpb) | copy_gain | Later occurrences, top-1 | Long documents: bytes 2,000–6,000 vs 0–500 |
|---|---:|---:|---:|---:|---:|
| Note 0.5B | 1.691 | 0.375 | 0.778 | 80.0 % | 0.268 |
| Verse 1B | 1.548 | 0.317 | 0.795 | 82.1 % | 0.265 |
| Canto 3.3B | 1.427 | 0.280 | 0.804 | 81.5 % | 0.265 |
| Qwen3-0.6B-Base | 1.235 | 0.198 | 0.840 | 86.2 % | 0.248 |
| Saga 7B | 1.279 | 0.209 | 0.837 | 85.9 % | 0.280 |
| **Odyssey 15B** | **1.135** | **0.181** | **0.841** | **87.6 %** | **0.282** |

Full numbers: [`../results/fresh_text_context_use.json`](../results/fresh_text_context_use.json).

## Run it

```bash
# build a set (stdlib only; one process per source host keeps the request rate polite)
python fetch_world.py raw arxiv,se,code,pmc,fedreg,hn,news,wiki_en,wiki_zh,wiki_old exclude_ids.txt
python clean_world.py raw data                      # ids, near-duplicates, short texts, small domains -> data/*.jsonl + MANIFEST.json
# score models
python world_score.py --hf Qwen/Qwen3-1.7B-Base --data data --out results/q3_17
python bpb_table.py data results                   # per-domain table
python world_fair.py data results q3_17 other_model   # fairness checks, common-byte headline, paired wins
python world_context.py data results q3_17 other_model
# overlap with your own training data (uint16 token shards)
python leak_scan.py results/leak.json tokenizer.json data '/path/to/shards/*.u16'
```

`world_fair.py` needs every model's tokenizer. Set `WF_TOKENIZERS` to a JSON file `{"NAME": "tokenizer.json or model dir"}`; any name
that is not listed is looked up under `WF_MODELS_DIR`. Odyssey checkpoints use `--epode CKPT.pt` together with `EPODE_HARNESS`,
`EPODE_TOKENIZER` and `EPODE_MODEL_CONFIG` (see [`world_score.py`](world_score.py)).

## Dev split ([`dev/`](dev/))

An earlier, smaller fresh set: 2,916 documents created after 2026-10, in 9 domains, each document cut to at most 6,000 bytes. We use it
for day-to-day checkpoint comparison, and it was never used to choose merge weights or data mixes. A sealed split of the same design
is fetched and only checksummed. It is scored only at milestones and then becomes the next dev split. Baselines:
[`../results/fresh_text_dev_split.md`](../results/fresh_text_dev_split.md).
