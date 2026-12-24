<div align="center">

# Epode Eval

**Evaluation and benchmarks for base and chat language models: reasoning, code, instruction following, function calling, long
context, fresh-text language modelling and tokenizer-independent understanding tests.**

[Models and training](https://github.com/epode-lab/epode) · [Post-training](https://github.com/epode-lab/epode-posttraining) · [Inference](https://github.com/epode-lab/epode-inference)

</div>

This is the evaluation code behind the [Epode](https://github.com/epode-lab/epode) models. It works on any model: a local Hugging Face
checkpoint, any OpenAI-compatible server (vLLM, SGLang, TGI, llama.cpp server), or a model inside a training process.

## Install

From a release wheel, with one command (Python 3.10 to 3.12; the releases list the wheel of each version with its `SHA256SUMS`):

```bash
pip install https://github.com/epode-lab/epode-eval/releases/download/v0.3.0/epode_eval-0.3.0-py3-none-any.whl
```

The core needs only the standard library. Local models need `[hf]` and the benchmark tasks need `[tasks]`, for example
`pip install "epode-eval[hf,tasks] @ https://github.com/epode-lab/epode-eval/releases/download/v0.3.0/epode_eval-0.3.0-py3-none-any.whl"`.
For development, from a checkout: `pip install -e ".[hf,tasks,dev]"`. To try it without a GPU or private weights, [Tiny Epode](https://github.com/epode-lab/epode/blob/main/tiny/README.md)
trains a small Epode model on a CPU in a few minutes and runs this package against it.

## Design rules

- **The model's own chat template, zero-shot, greedy.** No few-shot examples and no model-specific prompt wording, so a chat model
  is judged on how it answers a plain question.
- **Every rule is written down.** Answer extraction, code-test execution and constraint checking live in one module
  ([`epode_eval/scoring.py`](epode_eval/scoring.py)) and are described in [`docs/PROTOCOLS.md`](docs/PROTOCOLS.md).
- **Sample sizes and uncertainty come with every score.** Each task reports n and a 95 % bootstrap interval;
  [`stats.paired_diff`](epode_eval/stats.py) compares two models on the same items, which is the only fair way to call a change real.
  About 500 items give a standard error near 2.2 points.
- **Fixed, seeded samples.** Where a task uses a subset of a large test set, the subset is fixed by a seed; `--full` runs everything.
- **A failed request is not a wrong answer.** Every item gets one outcome: correct, wrong, refused, empty, timeout, server error,
  scorer error or unscored. The report counts them per task, and a run in which any task is incomplete exits with a non-zero status
  ([`docs/PROTOCOLS.md`](docs/PROTOCOLS.md)).
- **Tests that cannot be gamed.**
  - Code passes only if the tests run to the end: a sentinel is printed after the asserts, so `sys.exit(0)` in a solution is a fail.
  - Function calls are matched argument by argument (the BFCL AST rules), and calling nothing is the right answer on the irrelevance items.
  - RealBench compares the probability of two plain texts, so there is no format to learn and the tokenizer does not matter. Its items
    come from text written after the models' training data, and they are not published.
  - The fresh-text set and the language items cut from it are not published either, so they stay out of future training crawls; the
    builders make a set of the same design for any date. Generated suites (fluid reasoning, UEval) are rebuilt from a seed.
- **No test data in training.** The Epode training sets are filtered against every benchmark here with a 13-gram index (see the
  post-training repository).

## Suites

| Suite | What it measures | Items | For |
|---|---|---|---|
| [`epode_eval`](epode_eval/) chat suite | IFEval, IFBench, Multi-IF (3 turns, en / zh), GSM8K, GSM-Plus, MATH-500, HumanEval, MBPP, MMLU, C-Eval, LogiQA, BFCL v3, open-prompt hygiene (natural stop, loops, length) | 13 tasks, about 7,300 items | chat models |
| [`long_context`](long_context/) | RULER (13 tasks), needle-in-a-haystack grid (10 depths × English / Chinese), LongBench, LongBench v2, InfiniteBench, MRCR, NoLiMa, at 4K–128K tokens counted in each model's own tokenizer | 325 per RULER length | chat and base models |
| [`realbench`](realbench/) | Minimal pairs from fresh real-world text: language (entities, connectives, order, agreement), code (identifiers, behaviour-changing mutations), maths (coefficients, signs, variables) | 21,432 core pairs | base models |
| [`fresh_text`](fresh_text/) | Bits per byte on 10,011 documents from 22 domains, all published after every compared model's training data; fairness audit (same bytes, same context for every tokenizer), overlap scan against training data, learning from the context (rare-word reuse, position) | 10,011 documents | base models |
| [`fluid`](fluid/) | Reasoning without world knowledge: induction, variable binding, state tracking, invented operators, made-up translation tables, program output, ordering, sequences, tables, written rules; 5 levels each | 10,000 items | base models |
| [`lang`](lang/) | Real-world language understanding cut from the fresh documents: next paragraph, sentence order, numeric consistency, question–answer and title matching | 17,824 items | base models |
| [`ueval`](ueval/) | Understanding without an answer format: entity tracking, logic, event order, dialogue, persona consistency, coherence, maths, code output; English and Chinese, 4 levels | 8,160 items | base models |
| [`daily_lang`](daily_lang/) | Everyday language: English and Chinese grammar (BLiMP, ZhoBLiMP), commonsense and stories, pragmatics, dialogue, social norms | 7 units of lm-eval tasks | base models |
| [`frontier`](frontier/) | Frontier sets: OlympiadBench, AIME 2024 / 2025, Humanity's Last Exam (text-only), SimpleQA, LiveCodeBench v6 (problems from 2025 on), against any OpenAI-compatible server | 7,400 | chat models |
| [`compat`](compat/) | That a model directory loads with plain `transformers` and that its Jinja chat template (tool calling included) reproduces the training token ids | — | releases |

## Quick start

```bash
pip install -r requirements.txt          # or: pip install -e ".[hf,tasks]"
# chat suite on a local model (any architecture transformers can load)
python -m epode_eval.run --hf Qwen/Qwen3-8B --tasks ifeval,gsm8k,math500,humaneval --out results/qwen3-8b
# a model that ships its own code (such as an Epode directory): say so; a Hub id also needs the commit hash you reviewed
python -m epode_eval.run --hf ./odyssey_hf --trust-remote-code --tasks all --out results/odyssey
# the same against a server
python -m epode_eval.run --openai http://127.0.0.1:8000/v1 --model my-model --tasks all --out results/my-model
# quick check: 50 items per task (marked experimental in the report)
python -m epode_eval.run --hf PATH --tasks all --limit 50 --out results/smoke
# your own questions: a JSONL file of {"question", "answer"} rows, correct when the reply contains the answer (not a benchmark)
python -m epode_eval.run --openai http://127.0.0.1:8000/v1 --model my-model --tasks qa --qa my_questions.jsonl --out results/qa
```

A run that was interrupted or lost requests is continued with `--resume` (only the items without an answer are asked again). It is
refused unless the earlier run is the same run: same model, backend settings that change answers (sampling, template, revision,
weight hashes), harness version and items, and it must name the weights. The weights are named by their SHA-256: from a local
folder's manifest or files, from an epode-inference server's `/v1/models`, a Hub `--revision` commit, or
`--fingerprint checkpoint=<sha256>`. Without that, the resume is refused (`--resume-unverified` forces it and makes the report
Experimental), and no report is Official: a model name such as `odyssey-chat` can serve other weights tomorrow. A backend that
returns fewer replies than it was asked for has lost the rest: they count as server errors, so the run cannot be Official.
`epode-eval report DIR [DIR ...]` prints the tables of one or more runs, and `epode-eval compare A B` the paired difference per
task with its 95 % interval.

The run exits with status 0 only if every task is complete; `scores.json` is written in every case and says which task failed and
why. HumanEval and MBPP run model-written code on your machine with resource limits but without a sandbox: evaluate models you do not
trust inside a throw-away container.

IFBench and Multi-IF use the checker classes of their official repositories:
`git clone https://github.com/allenai/IFBench` and `git clone https://github.com/facebookresearch/Multi-IF`, then point
`EPODE_EVAL_IFBENCH` and `EPODE_EVAL_MULTIIF` at the clones.

Long context:

```bash
cd long_context && python longx_fetch_data.py                 # public benchmark data into ./evaldata
python run_hf.py --hf PATH --benches ruler,niah --lengths 4k,8k,16k,32k --out ../results/lc_mymodel
```

RealBench scores a model with `python realbench/pair_score.py --hf PATH --items CORE_DIR --out PREFIX`; the item builders
(`make_pairs.py`, `build_core.py`) make a new item set from your own fresh documents. Our item set is kept private on purpose.

## Results

Current numbers for the Epode models and the reference models are in [`results/README.md`](results/README.md). In short:

- **RealBench** (medium + hard pairs): Odyssey 15B, still in training, scores 84.73. That puts it between Qwen3-1.7B-Base (85.27) and
  Saga 7B (84.08). Code 89.79, maths 91.04.
- **Fresh text** (bits per byte, lower is better): Qwen3-14B-Base and Qwen3-30B-A3B-Base 0.599, DeepSeek-V2-Lite 0.661, Odyssey 15B
  0.706, Saga 7B 0.725 (15 models). Odyssey makes the most use of new words that the document itself has introduced.
- **Fluid reasoning** (0 = guessing, 1 = all correct): Qwen3-14B-Base 0.64, Saga 7B 0.40, Odyssey 15B 0.36 (15 models).
- **Odyssey 15B base** at step 39,750 (167B of 300B tokens): avg8 71.23, MMLU 52.33, MMLU-Pro 27.28, GSM8K 59.89.
- **Odyssey 15B chat** after SFT and RL (r003): IFEval 60.4, GSM8K 64.4, HumanEval 50.0, MMLU 51.8, natural stop 96.7 %, loops 2.7 %.
- **Long context**: the base model was trained at 4,096 tokens. RULER goes 66.0 → 20.2 from 4K to 16K; long-context training is in
  progress.

## Layout

```
epode_eval/       chat suite: backends (Hugging Face, OpenAI-compatible, callable), tasks, scoring, statistics, command line
long_context/     request builders and scorers of the long-context benchmarks, a runner for any Hugging Face model, a runner for
                  in-process models (lx_task.py), the length-aware attention patch used by Epode (patch_logn.py)
realbench/        minimal-pair item builder, core-set selection, scorer, summary with document-level intervals
fresh_text/       fresh-document fetcher and cleaner, per-byte scorer, fairness audit, training-data overlap scan, context-use
                  analysis; dev/ = the earlier dev split (builder and scorer)
fluid/            knowledge-free reasoning item generator and whole-string scorer
lang/             real-world language items cut from fresh documents, and their scorer
ueval/            UEval items (data/), generator, independent verifier, lm-eval task builder, summary
daily_lang/       everyday-language units (lm-eval task groups) and their runner
frontier/         frontier-benchmark fetcher and runner (server based), results of the Odyssey chat model
compat/           Jinja chat template with tool calling, Hugging Face directory builder, template and loading tests
results/          result tables
docs/             protocols of every task
```

## Licences

Code: Apache-2.0. The benchmarks are downloaded at run time from their owners and keep their own licences (for example Multi-IF is
CC BY-NC 2.0 and NoLiMa uses the Adobe Research licence, both non-commercial; BFCL is Apache-2.0).
