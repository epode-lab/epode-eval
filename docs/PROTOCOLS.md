# Protocols

Common to every chat task: one user message with the plain question, the model's own chat template with the generation prompt, greedy
decoding, the model's end-of-turn tokens as stop. Reported for every task: `_n` items, `_stop` share of replies that ended by
themselves (not cut by the length limit), `_loop` share of looping replies (a line of more than 10 characters three times, or three
repeated 12-word windows), `_len` mean reply length in tokens, `_ci95` percentile bootstrap interval of the score.

| Task | Source | Items | Max new tokens | Prompt | Score |
|---|---|---:|---:|---|---|
| ifeval | google/IFEval | 541 | 1,024 | the prompt | prompt-level strict accuracy (all instructions followed); instruction-level in `ifeval_inst`. Checkers: lm-eval's copy of the official ones; None-valued kwargs dropped; instructions that take the prompt receive it |
| ifbench | allenai/IFBench_test | 300 | 1,024 | the prompt | prompt-level strict and loose (any of the eight IFEval loose variants passes) with the IFBench checker classes |
| multi_if | facebook/Multi-IF | 150 en + 150 zh conversations | 768 per turn | three user turns; each answered given the model's own earlier replies | per language: prompt-level strict accuracy per turn, mean of the three turns |
| gsm8k | openai/gsm8k test | first 500 (1,319 with --full) | 512 | the question | final answer = last `\boxed{}` content, else last number; equivalent to the gold answer under math_verify |
| gsm_plus | qintongli/GSM-Plus test | seeded 600 | 512 | the question | as gsm8k |
| math500 | HuggingFaceH4/MATH-500 | 500 | 768 | the problem | as gsm8k (math_verify on the last boxed value) |
| humaneval | openai/openai_humaneval | 164 | 768 | "Complete the following Python function. Reply with the full function in one Python code block." + the stub | longest fenced block (the stub is prepended if the function is not defined in it) + official tests; passes only if a sentinel printed after the tests appears (10 s limit) |
| mbpp | google-research-datasets/mbpp (full) test | 500 | 640 | the task text + "Your code should pass these tests:" + the asserts | longest fenced block + the asserts, sentinel rule |
| mmlu | cais/mmlu test | seeded 1,200 (14,042 with --full) | 256 | question + "Answer choices:" + "(A) …" | the last explicit "answer is X" / "Answer: X" / boxed X; else the first "(X)"; else the last standalone letter of the last line |
| logiqa | EleutherAI/logiqa test | 651 | 256 | context + question + choices as mmlu | as mmlu |
| ceval | ceval/ceval-exam validation, 52 subjects | seeded 600 | 128 | question + "A. … D." + 请直接回答正确选项的字母。 | first "答案是 X" or first standalone A–D |
| bfcl | BFCL v3: simple 400, multiple 200, parallel 200, parallel_multiple 200, irrelevance 240 | 1,240 | 384 | the question; the functions passed as `tools` | calls from native tool_calls or `<tool_call>` JSON blocks; each expected call matched by a distinct emitted call (name, every required argument present, value among the accepted values; strings compared without case, spaces and `, . / - _ * ^`; 5 = 5.0; no unlisted argument); irrelevance: no call. `bfcl` = unweighted mean of the four call categories (the leaderboard's definition); `bfcl_ci95` is the interval of the pooled call items |
| open | 200 AlpacaEval instructions (seeded) or your file | 200 | 768 | the instruction | stop, loop, length, and language match (`open_lang_match`: share of replies in the language of a clearly English or Chinese prompt) |

## What happens to every item

The report (`scores.json`, schema `epode.eval.result/1`, specified in
[epode-lab/epode `specs/`](https://github.com/epode-lab/epode/tree/main/specs)) gives every item exactly one outcome and counts
them per task; `samples.jsonl` has the outcome of each item.

| Outcome | Meaning | In the score |
|---|---|---|
| `correct`, `wrong` | the model answered and the checker marked the answer | yes |
| `refused` | the reply opens by declining to answer (English or Chinese patterns, first 200 characters); a split of the replies that were not correct | counts as not correct |
| `empty` | the server answered with no text and no tool call | counts as not correct |
| `timeout` | no answer within the time limit, after the retries | no answer exists |
| `server_error` | connection refused or reset, HTTP error, unreadable response, after the retries; HTTP 400 / 401 / 403 / 404 / 422 are not retried | no answer exists |
| `scorer_error` | the checker raised on the item, or the generated code could not be started | no mark exists |
| `unscored` | the task gives the item no mark (an open prompt in no clear language) | not part of the score |

A task is `complete` when its data loaded, every item was answered and the checker ran on every item. Otherwise its status is
`load_error` (the data), `run_error` (the backend raised), or `incomplete` (some items timed out, were lost to the server or could not
be checked; or a checker library is missing, for example `math_verify`, so that a weaker rule ran). The numbers of a task that is not
complete are written for diagnosis and are not a result: items without an answer or a mark count as not correct, so an incomplete
task can only read low, never high.

Every requested task is tried and the report is always written, also when the run is interrupted (`status: aborted`). The command
exits with 0 when every task is complete and with 2 otherwise; `--no-strict` exits 0 but the report keeps the marks. A run is marked
`official` only when it is strict, has no `--limit` and every task is complete; anything else is `experimental`.

## Code that runs on your machine

- **Generated code** (HumanEval, MBPP, LiveCodeBench): each program runs in a fresh `python -I` in its own temporary directory and
  process group, with only `PATH` in its environment and hard limits on CPU time, memory (Linux) and written file size; the group is
  killed at the time limit. This is not a security sandbox: the program can read what the user can read and can reach the network.
  Evaluate models you do not trust inside a throw-away container or VM.
- **Model code** (`trust_remote_code`): off by default. `--trust-remote-code` turns it on; for a model id on the Hub it also needs
  `--revision` with the full commit hash of the code you read. A local directory needs no revision.
- **Dataset loader scripts** (LogiQA, LiveCodeBench): run at a commit hash fixed in the source.

## Comparing two models

Use the same items (same seeds, same `--limit`), then `epode_eval.stats.paired_diff(a, b)` on the per-item marks of `samples.jsonl`.
A difference is reported as real only when the 95 % paired interval excludes zero; a single task moving by less than about two
standard errors (about 4 points at n = 500) is noise.

## Long context

Requests are built per model with its own tokenizer, so "16K" means 16,384 of that model's tokens including the chat template and the
reply budget (RULER's rule). RULER: the 13 standard tasks with the official templates, answer prefixes and metrics (string match all /
part); haystack = public-domain books. Two of its tasks, variable tracking and common-words extraction, contain a worked example in the
prompt; at long lengths models often copy that example's answer, so judge these two with care and look at retention against 4K.
Needle grid: 10 depths × English / Chinese × 2 repetitions per length.

## RealBench

Pairs: the same real document with one controlled change after a shared prefix; the model passes an item when log P(prefix + original)
> log P(prefix + changed). Every string is scored with the model's own tokenizer and start token, so models with different tokenizers
are directly comparable. The blind score (without the prefix) is computed too; pairs a reference model separates blind are surface
artefacts and are excluded from the scored "medium + hard" tiers. Intervals resample whole documents.
