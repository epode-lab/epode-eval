# Changelog

## Unreleased

Correctness (each with a test that fails on 0.2.0):

- **`--resume` refuses another run's answers.** Every report has a `fingerprint` (model, the backend settings that change answers,
  harness version, item set) and every task a `request` (token budget, item count, hash of messages and tools). A resume into a
  report with another fingerprint is refused, and so is one into a report that has none (0.2.0 reports) or no report. Before
  this, model B resumed in model A's folder took A's answers without asking B anything. A task whose request changed is asked
  again. `--fingerprint KEY=VALUE` adds what else identifies the model (a checkpoint hash). For a local model folder with an
  `epode_checkpoint.json`, its weight hashes are added automatically.
- **Reply counts are enforced.** The item count comes from the task, not from what the backend returned. A missing reply is a
  `server_error`, so the task is incomplete and the run cannot be Official. Before this, 1 reply for 5 items reported 100 % and
  Official. Extra replies, or a scorer returning another number of marks than items, fail the task; the records use
  `zip(strict=True)`.
- **A resumed run keeps every earlier task's samples.** It covers all tasks of the earlier run. A task that fails to load or run
  this time keeps its earlier samples.
- Resume reuses answers in linear time (the asked set was rebuilt for every item).
- A task can mark itself as not a benchmark (`official = False`). Such tasks are never in an Official report; the `qa` task is one.

- `--qa FILE` adds the task `qa`: your own questions from a JSONL file of `{"question", "answer"}` rows, correct when the reply
  contains the answer. For quick checks such as the Tiny Epode quick start; it is not a benchmark.
- Packaging: SPDX licence, classifiers for Python 3.10–3.12, project URLs, and a lower and an upper bound on every optional
  dependency. CI installs the built wheel alone and uses it on 3.10, 3.11 and 3.12. On a tag, the release files and
  `SHA256SUMS` are attached to the GitHub release.
- The integration CI also runs Tiny Epode (the whole pipeline on a tiny model trained from scratch on CPU) against this
  repository.

## 0.2.0 (2026-12-24)

Changes that alter what a run does:

- **A failed request is no longer scored as an empty answer.** The server backend reports `timeout` and `server_error` per
  request; HTTP 400, 401, 403, 404 and 422 are not retried.
- **Every item has one outcome** (correct, wrong, refused, empty, timeout, server error, scorer error, unscored), counted per task
  in `scores.json` and written per item in `samples.jsonl`.
- **Strict by default.** The run exits with status 2 unless every task is complete; `--no-strict` exits 0 and marks the run
  experimental. Every requested task is tried, and the report is always written, also after a load error in the last task, a
  backend crash or an interruption.
- **`trust_remote_code` is off by default.** `--trust-remote-code` turns it on; a Hub model id also needs `--revision` with a full
  commit hash. The LogiQA and LiveCodeBench loader scripts run at a fixed commit.
- A checker that raises on an item no longer counts as a wrong answer (IFEval, IFBench, Multi-IF); a missing `math_verify`
  is reported instead of silently replaced by exact string matching.
- Generated code runs with hard limits on CPU time, memory (Linux) and file size, an environment that holds only `PATH`, and its
  process group is killed at the time limit. It is still not a sandbox.
- `frontier/run.py` counts failed requests per task and exits with status 2 when there are any; `frontier/fetch.py` exits
  non-zero when a set could not be fetched.

Added: `--resume` (keeps the answers already in the output folder, asks only the missing, timed-out and lost items, checks every
item again); `epode-eval report` (tables of one or more runs) and `epode-eval compare` (paired difference per task with its
interval); `scores.json` follows `epode.eval.result/1` (the old flat keys are kept); `pyproject.toml` and the `epode-eval` command;
`--timeout`, `--retries`; CPU tests of the backend and the runner.

## 0.1.0

First release.
