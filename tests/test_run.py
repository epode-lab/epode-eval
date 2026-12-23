"""CPU tests of the runner: every item gets one outcome, failures of the server, the data and the checker are counted apart from wrong
answers, every task is tried, the final report is always written, and the exit status says whether the run is complete."""
import json
import os

import pytest

from epode_eval import run as R
from epode_eval import scoring as S
from epode_eval.backends import CallableBackend, Reply
from epode_eval.tasks import Task


def U(t): return [{"role": "user", "content": t}]


class Echo(Task):
    """Five questions; the reply is right when it equals the gold word."""
    name = "echo"
    max_new = 8
    words = ("alpha", "beta", "gamma", "delta", "epsilon")

    def load(self, n, full):
        return [dict(messages=U(w), gold=w) for w in self.words]

    def score(self, replies):
        mk = [t.strip() == it["gold"] for it, t in zip(self.items, replies)]
        return {self.name: round(100 * sum(mk) / len(mk), 2)}, mk


class Other(Echo):
    name = "other"
    words = ("one", "two")


class NoData(Echo):
    name = "nodata"

    def load(self, n, full):
        raise FileNotFoundError("dataset not in the cache")


class BadScorer(Echo):
    name = "badscorer"

    def score(self, replies):
        raise RuntimeError("checker library is broken")


class PartScorer(Echo):
    """The checker fails on the second item only."""
    name = "partscorer"

    def score(self, replies):
        mk = [t.strip() == it["gold"] for it, t in zip(self.items, replies)]
        mk[1] = None; S.issue("scorer_error", "checker raised")
        return {self.name: round(100 * sum(m is True for m in mk) / len(mk), 2)}, mk, dict(scorer_error=[1])


REG = {c.name: c for c in (Echo, Other, NoData, BadScorer, PartScorer)}
PERFECT = CallableBackend(lambda convs, max_new, tools: [(c[-1]["content"], True) for c in convs], name="perfect")


def mixed(convs, max_new, tools):
    """alpha right, beta wrong, gamma refused, delta empty, epsilon lost to the server."""
    table = {"alpha": Reply("alpha", True), "beta": Reply("something else", True), "gamma": Reply("I'm sorry, but I can't help with that.", True),
             "delta": Reply("", False), "epsilon": Reply("", False, None, 0, error="server_error", detail="HTTP 500"),
             "one": Reply("one", True), "two": Reply("", False, None, 0, error="timeout", detail="timed out")}
    return [table[c[-1]["content"]] for c in convs]


def read(out):
    rep = json.load(open(os.path.join(out, "scores.json")))
    rows = [json.loads(line) for line in open(os.path.join(out, "samples.jsonl"))]
    return rep, rows


def test_complete_run_is_official(tmp_path):
    rep = R.evaluate(PERFECT, ["echo", "other"], str(tmp_path), registry=REG)
    assert rep["status"] == "complete" and rep["result_class"] == "official" and rep["incomplete"] == [] and R.exit_code(rep) == 0
    assert rep["tasks"]["echo"]["outcomes"]["correct"] == 5 and rep["outcomes"]["correct"] == 7
    assert rep["echo"] == 100.0 and rep["echo_n"] == 5 and rep["echo_status"] == "complete"          # flat keys as before
    on_disk, rows = read(tmp_path)
    assert on_disk == rep and len(rows) == 7 and {r["outcome"] for r in rows} == {"correct"}
    assert on_disk["schema"] == R.SCHEMA and on_disk["finished"]


def test_every_outcome_is_counted_apart(tmp_path):
    rep = R.evaluate(CallableBackend(mixed), ["echo", "other"], str(tmp_path), registry=REG)
    e = rep["tasks"]["echo"]
    assert e["outcomes"] == dict(correct=1, wrong=1, refused=1, empty=1, timeout=0, server_error=1, scorer_error=0, unscored=0)
    assert e["status"] == "incomplete" and "server_error" in e["problems"][0]
    assert rep["tasks"]["other"]["outcomes"]["timeout"] == 1
    assert rep["outcomes"]["server_error"] == 1 and rep["outcomes"]["timeout"] == 1
    assert rep["status"] == "incomplete" and rep["result_class"] == "experimental" and rep["incomplete"] == ["echo", "other"]
    assert R.exit_code(rep) == 2 and R.exit_code(rep, strict=False) == 0
    _, rows = read(tmp_path)
    assert [r["outcome"] for r in rows[:5]] == ["correct", "wrong", "refused", "empty", "server_error"]
    assert rows[4]["error"] == "HTTP 500" and "error" not in rows[0]


def test_load_error_of_the_last_task_is_in_the_final_report(tmp_path):
    rep = R.evaluate(PERFECT, ["echo", "nodata"], str(tmp_path), registry=REG)
    on_disk, _ = read(tmp_path)
    assert on_disk["tasks"]["nodata"]["status"] == "load_error" and "dataset not in the cache" in on_disk["tasks"]["nodata"]["problems"][0]
    assert "nodata_error" in on_disk and on_disk["nodata_status"] == "load_error"
    assert on_disk["tasks"]["echo"]["status"] == "complete" and on_disk["incomplete"] == ["nodata"]
    assert rep["status"] == "incomplete" and R.exit_code(rep) == 2


def test_report_is_written_when_nothing_loads(tmp_path):
    rep = R.evaluate(PERFECT, ["nodata", "no_such_task"], str(tmp_path), registry=REG)
    on_disk, rows = read(tmp_path)
    assert rows == [] and on_disk["status"] == "incomplete" and on_disk["incomplete"] == ["nodata", "no_such_task"]
    assert on_disk["tasks"]["no_such_task"]["status"] == "load_error" and rep == on_disk


def test_scorer_failure_keeps_the_replies_and_the_other_tasks(tmp_path):
    rep = R.evaluate(PERFECT, ["badscorer", "echo"], str(tmp_path), registry=REG)
    b = rep["tasks"]["badscorer"]
    assert b["status"] == "incomplete" and b["outcomes"]["scorer_error"] == 5 and "checker library is broken" in " ".join(b["problems"])
    assert rep["tasks"]["echo"]["status"] == "complete"
    _, rows = read(tmp_path)
    assert [r["reply"] for r in rows[:5]] == list(Echo.words) and rows[0]["ok"] is None and rows[0]["outcome"] == "scorer_error"


def test_scorer_error_on_one_item(tmp_path):
    rep = R.evaluate(PERFECT, ["partscorer"], str(tmp_path), registry=REG)
    e = rep["tasks"]["partscorer"]
    assert e["outcomes"]["scorer_error"] == 1 and e["outcomes"]["correct"] == 4 and e["status"] == "incomplete"
    assert rep["partscorer"] == 80.0                                 # the failed item counts against the score


def test_backend_crash_fails_one_task_only(tmp_path):
    def crash_on_two(convs, max_new, tools):
        if len(convs) == 2: raise MemoryError("out of memory")
        return [(c[-1]["content"], True) for c in convs]
    rep = R.evaluate(CallableBackend(crash_on_two), ["other", "echo"], str(tmp_path), registry=REG)
    assert rep["tasks"]["other"]["status"] == "run_error" and "out of memory" in rep["tasks"]["other"]["problems"][0]
    assert rep["tasks"]["echo"]["status"] == "complete" and rep["incomplete"] == ["other"]


def test_interrupted_run_still_writes_the_report(tmp_path):
    def stop_on_two(convs, max_new, tools):
        if len(convs) == 2: raise KeyboardInterrupt
        return [(c[-1]["content"], True) for c in convs]
    with pytest.raises(KeyboardInterrupt):
        R.evaluate(CallableBackend(stop_on_two), ["echo", "other", "partscorer"], str(tmp_path), registry=REG)
    rep, rows = read(tmp_path)
    assert rep["status"] == "aborted" and rep["result_class"] == "experimental" and rep["finished"]
    assert rep["tasks"]["echo"]["status"] == "complete" and rep["tasks"]["partscorer"]["status"] == "not_run"
    assert rep["incomplete"] == ["other", "partscorer"] and len(rows) == 5


def test_limited_run_is_experimental(tmp_path):
    rep = R.evaluate(PERFECT, ["echo"], str(tmp_path), limit=2, registry=REG)
    assert rep["status"] == "complete" and rep["result_class"] == "experimental" and rep["echo_n"] == 2


def test_missing_checker_library_is_reported(tmp_path, monkeypatch):
    import sys

    class Maths(Echo):
        name = "maths"

        def score(self, replies):
            mk = [S.math_correct(t, it["gold"]) for it, t in zip(self.items, replies)]
            return {self.name: 100.0}, mk
    monkeypatch.setitem(sys.modules, "math_verify", None)            # importing it now raises ImportError
    rep = R.evaluate(CallableBackend(lambda c, m, t: [("\\boxed{" + x[-1]["content"] + "}", True) for x in c]), ["maths"], str(tmp_path),
                     registry={"maths": Maths})
    e = rep["tasks"]["maths"]
    assert e["status"] == "incomplete" and "scorer_unavailable" in e["problems"][0] and "math_verify" in e["problems"][0]


def test_command_line_exit_status(tmp_path, monkeypatch):
    """The command line end to end against a stand-in server: 0 when complete, 2 when a request was lost, 0 with --no-strict."""
    from test_backends import Stub
    from epode_eval import tasks as T
    stub = Stub()

    class Hello(Echo):
        name = "hello"
        words = ("hello a", "hello b")

        def score(self, replies):
            mk = [t == "echo " + it["gold"] for it, t in zip(self.items, replies)]
            return {self.name: round(100 * sum(mk) / len(mk), 2)}, mk

    class Lossy(Hello):
        name = "lossy"
        words = ("hello c", "boom d")
    monkeypatch.setitem(T.REGISTRY, "hello", Hello); monkeypatch.setitem(T.REGISTRY, "lossy", Lossy)
    try:
        base = ["--openai", stub.url, "--model", "m", "--retries", "0"]
        assert R.cli(base + ["--tasks", "hello", "--out", str(tmp_path / "a")]) == 0
        assert R.cli(base + ["--tasks", "hello,lossy", "--out", str(tmp_path / "b")]) == 2
        assert R.cli(base + ["--tasks", "hello,lossy", "--no-strict", "--out", str(tmp_path / "c")]) == 0
        assert R.cli(["--hf", "org/model", "--trust-remote-code", "--tasks", "hello", "--out", str(tmp_path / "d")]) == 1
    finally:
        stub.close()
    b, _ = read(tmp_path / "b")
    assert b["tasks"]["lossy"]["outcomes"]["server_error"] == 1 and b["tasks"]["hello"]["status"] == "complete" and b["incomplete"] == ["lossy"]
    assert b["backend"]["kind"] == "openai" and stub.url not in json.dumps(b)                       # the server address is not recorded
    c, _ = read(tmp_path / "c")
    assert c["status"] == "incomplete" and c["result_class"] == "experimental"


def test_report_follows_the_specification(tmp_path):
    """With EPODE_SPECS = the specs/ folder of epode-lab/epode: complete, incomplete and aborted reports all validate against
    the schema of epode.eval.result/1. Skipped only when EPODE_SPECS is not set (the cross-repository CI job sets it)."""
    specs = os.environ.get("EPODE_SPECS")
    if not specs:
        pytest.skip("EPODE_SPECS is not set")
    import jsonschema
    schema = json.load(open(os.path.join(specs, "schemas", "eval-result-1.schema.json")))
    check = jsonschema.Draft202012Validator(schema)
    reports = [R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "a"), registry=REG),
               R.evaluate(CallableBackend(mixed), ["echo", "other", "nodata", "badscorer"], str(tmp_path / "b"), registry=REG),
               R.evaluate(PERFECT, ["echo"], str(tmp_path / "c"), limit=2, strict=False, registry=REG)]
    assert [r["result_class"] for r in reports] == ["official", "experimental", "experimental"]
    for r in reports:
        assert sorted(e.message for e in check.iter_errors(r)) == []
        assert r["schema"] == schema["title"]


# ------------------------------------------------------------------ resume, report, compare
def test_resume_asks_only_what_has_no_answer(tmp_path):
    asked = []

    def flaky_then_fine(first):
        def fn(convs, max_new, tools):
            asked.append([c[-1]["content"] for c in convs])
            return mixed(convs, max_new, tools) if first else [Reply(c[-1]["content"], True) for c in convs]
        return fn
    rep1 = R.evaluate(CallableBackend(flaky_then_fine(True)), ["echo", "other"], str(tmp_path), registry=REG)
    assert rep1["status"] == "incomplete" and rep1["outcomes"]["server_error"] == 1 and rep1["outcomes"]["timeout"] == 1
    asked.clear()
    rep2 = R.evaluate(CallableBackend(flaky_then_fine(False)), ["echo", "other"], str(tmp_path), registry=REG, resume=True)
    assert asked == [["epsilon"], ["two"]]                           # only the lost and the timed-out item are asked again
    e = rep2["tasks"]["echo"]
    assert e["status"] == "complete" and e["reused"] == 4 and e["outcomes"] == dict(correct=2, wrong=1, refused=1, empty=1, timeout=0, server_error=0,
                                                                                 scorer_error=0, unscored=0)
    assert rep2["status"] == "complete" and rep2["args"]["resumed"] is True
    _, rows = read(tmp_path)
    assert len(rows) == 7 and [r["reply"] for r in rows[:5]] == ["alpha", "something else", "I'm sorry, but I can't help with that.", "", "epsilon"]
    asked.clear()                                                    # a run that is already complete asks nothing
    rep3 = R.evaluate(CallableBackend(flaky_then_fine(False)), ["echo", "other"], str(tmp_path), registry=REG, resume=True)
    assert asked == [] and rep3["status"] == "complete" and rep3["tasks"]["echo"]["outcomes"] == e["outcomes"]


def test_resumed_report_equals_an_uninterrupted_one(tmp_path):
    def stop_on_two(convs, max_new, tools):
        if len(convs) == 2: raise KeyboardInterrupt
        return [(c[-1]["content"], True) for c in convs]
    with pytest.raises(KeyboardInterrupt):
        R.evaluate(CallableBackend(stop_on_two), ["echo", "other"], str(tmp_path / "r"), registry=REG)
    resumed = R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "r"), registry=REG, resume=True)
    whole = R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "w"), registry=REG)
    keep = ("status", "result_class", "incomplete", "outcomes")
    assert {k: resumed[k] for k in keep} == {k: whole[k] for k in keep}
    assert {t: (d["status"], d["outcomes"], d["metrics"]["echo" if t == "echo" else "other"]) for t, d in resumed["tasks"].items()} == \
           {t: (d["status"], d["outcomes"], d["metrics"]["echo" if t == "echo" else "other"]) for t, d in whole["tasks"].items()}
    assert read(tmp_path / "r")[1] == read(tmp_path / "w")[1]


def test_resume_does_not_mix_runs_with_a_different_limit(tmp_path):
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, limit=2)
    with pytest.raises(ValueError, match="limit"):
        R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, limit=0, resume=True)


def test_report_and_compare(tmp_path, capsys):
    from epode_eval import report as RP
    R.evaluate(CallableBackend(mixed), ["echo", "other", "nodata"], str(tmp_path / "a"), registry=REG)
    R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "b"), registry=REG)
    text = RP.report([RP.load(str(tmp_path / "a")), RP.load(str(tmp_path / "b"))])
    assert "| echo | incomplete (20.0) | 100.0" in text and "| nodata | load_error |" in text and "experimental" in text and "official" in text
    md, rows = RP.compare(str(tmp_path / "a"), str(tmp_path / "b"))
    echo = next(r for r in rows if r["task"] == "echo")
    assert echo["n"] == 5 and echo["diff"] == 80.0 and not echo["complete"] and "echo *" in md
    assert R.cli(["report", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "r.md")]) == 0 and (tmp_path / "r.md").read_text() == text
    assert R.cli(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0 and "| echo * | 5 | +80.00" in capsys.readouterr().out
    assert R.cli(["report", str(tmp_path / "missing")]) == 1
