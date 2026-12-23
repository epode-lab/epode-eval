# Changelog

## 0.2.0 (not yet released)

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
