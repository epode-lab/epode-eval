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
IDENT = dict(kind="callable", fingerprint={"checkpoint": "a" * 64})      # an immutable identity of the weights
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
    rep = R.evaluate(PERFECT, ["echo", "other"], str(tmp_path), registry=REG, backend_info=IDENT)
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
    reports = [R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "a"), registry=REG, backend_info=IDENT),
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
    rep1 = R.evaluate(CallableBackend(flaky_then_fine(True)), ["echo", "other"], str(tmp_path), registry=REG, backend_info=IDENT)
    assert rep1["status"] == "incomplete" and rep1["outcomes"]["server_error"] == 1 and rep1["outcomes"]["timeout"] == 1
    asked.clear()
    rep2 = R.evaluate(CallableBackend(flaky_then_fine(False)), ["echo", "other"], str(tmp_path), registry=REG, backend_info=IDENT, resume=True)
    assert asked == [["epsilon"], ["two"]]                           # only the lost and the timed-out item are asked again
    e = rep2["tasks"]["echo"]
    assert e["status"] == "complete" and e["reused"] == 4 and e["outcomes"] == dict(correct=2, wrong=1, refused=1, empty=1, timeout=0, server_error=0,
                                                                                 scorer_error=0, unscored=0)
    assert rep2["status"] == "complete" and rep2["args"]["resumed"] is True
    _, rows = read(tmp_path)
    assert len(rows) == 7 and [r["reply"] for r in rows[:5]] == ["alpha", "something else", "I'm sorry, but I can't help with that.", "", "epsilon"]
    asked.clear()                                                    # a run that is already complete asks nothing
    rep3 = R.evaluate(CallableBackend(flaky_then_fine(False)), ["echo", "other"], str(tmp_path), registry=REG, backend_info=IDENT, resume=True)
    assert asked == [] and rep3["status"] == "complete" and rep3["tasks"]["echo"]["outcomes"] == e["outcomes"]


def test_resumed_report_equals_an_uninterrupted_one(tmp_path):
    def stop_on_two(convs, max_new, tools):
        if len(convs) == 2: raise KeyboardInterrupt
        return [(c[-1]["content"], True) for c in convs]
    with pytest.raises(KeyboardInterrupt):
        R.evaluate(CallableBackend(stop_on_two, name="perfect"), ["echo", "other"], str(tmp_path / "r"), registry=REG, backend_info=IDENT)   # the same model
    resumed = R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "r"), registry=REG, backend_info=IDENT, resume=True)
    whole = R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "w"), registry=REG, backend_info=IDENT)
    keep = ("status", "result_class", "incomplete", "outcomes")
    assert {k: resumed[k] for k in keep} == {k: whole[k] for k in keep}
    assert {t: (d["status"], d["outcomes"], d["metrics"]["echo" if t == "echo" else "other"]) for t, d in resumed["tasks"].items()} == \
           {t: (d["status"], d["outcomes"], d["metrics"]["echo" if t == "echo" else "other"]) for t, d in whole["tasks"].items()}
    strip = lambda rows: [{k: v for k, v in r.items() if k != "run_id"} for r in rows]              # noqa: E731
    assert strip(read(tmp_path / "r")[1]) == strip(read(tmp_path / "w")[1])


def test_resume_does_not_mix_runs_with_a_different_limit(tmp_path):
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT, limit=2)
    with pytest.raises(ValueError, match="limit"):
        R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT, limit=0, resume=True)


def test_report_and_compare(tmp_path, capsys):
    from epode_eval import report as RP
    R.evaluate(CallableBackend(mixed), ["echo", "other", "nodata"], str(tmp_path / "a"), registry=REG)
    R.evaluate(PERFECT, ["echo", "other"], str(tmp_path / "b"), registry=REG, backend_info=IDENT)
    text = RP.report([RP.load(str(tmp_path / "a")), RP.load(str(tmp_path / "b"))])
    assert "| echo | incomplete (20.0) | 100.0" in text and "| nodata | load_error |" in text and "experimental" in text and "official" in text
    md, rows = RP.compare(str(tmp_path / "a"), str(tmp_path / "b"))
    echo = next(r for r in rows if r["task"] == "echo")
    assert echo["n"] == 5 and echo["diff"] == 80.0 and not echo["complete"] and "echo *" in md
    assert R.cli(["report", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "r.md")]) == 0 and (tmp_path / "r.md").read_text() == text
    assert R.cli(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0 and "| echo * | 5 | 100 % | +80.00" in capsys.readouterr().out
    assert R.cli(["report", str(tmp_path / "missing")]) == 1


def test_qa_task_from_a_jsonl_file(tmp_path, monkeypatch):
    """--qa FILE adds the task "qa": correct when the reply contains the answer (case ignored); a row without a string question
    or answer is refused when the task is made."""
    from epode_eval.tasks import qa_task
    f = tmp_path / "q.jsonl"
    f.write_text('{"question": "capital of France?", "answer": "Paris"}\n{"id": "b", "question": "2+2?", "answer": "4"}\n')
    replies = {"capital of France?": "It is paris.", "2+2?": "five"}
    be = CallableBackend(lambda convs, max_new, tools: [(replies[c[-1]["content"]], True) for c in convs], name="m")
    rep = R.evaluate(be, ["qa"], str(tmp_path / "out"), registry={"qa": qa_task(str(f))})
    assert rep["status"] == "complete" and rep["tasks"]["qa"]["metrics"]["qa"] == 50.0
    assert rep["result_class"] == "experimental"                 # own questions are never an Official result
    assert rep["tasks"]["qa"]["outcomes"]["correct"] == 1 and rep["tasks"]["qa"]["outcomes"]["wrong"] == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"question": "x"}\n')
    with pytest.raises(ValueError):
        qa_task(str(bad))


# ------------------------------------------------------------------ run identity and completeness
WRONG = CallableBackend(lambda convs, max_new, tools: [("no", True) for c in convs], name="wrong")


def test_resume_rejects_a_different_model(tmp_path):
    """Model B resumed in model A's folder must not take A's answers (it would score 100 without being asked anything)."""
    a = R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT)
    assert a["tasks"]["echo"]["metrics"]["echo"] == 100.0
    with pytest.raises(ValueError, match="different run.*model"):
        R.evaluate(WRONG, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT, resume=True)
    assert json.load(open(tmp_path / "scores.json"))["model"] == "perfect"         # the earlier run is left as it was


def test_resume_rejects_a_different_checkpoint_or_sampling(tmp_path):
    info = dict(kind="openai", extra={"temperature": 0.0}, fingerprint={"checkpoint": "a" * 64})
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=info)
    for changed, what in ((dict(info, fingerprint={"checkpoint": "b" * 64}), "identity"), (dict(info, extra={"temperature": 0.7}), "backend")):
        with pytest.raises(ValueError, match=f"different run.*{what}"):
            R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=changed, resume=True)
    rep = R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=dict(info, timeout=5, retries=0), resume=True)
    assert rep["tasks"]["echo"]["reused"] == 5                                    # time-outs and retries do not change answers


def test_resume_refuses_a_run_that_cannot_be_identified(tmp_path):
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG)
    rep = json.load(open(tmp_path / "scores.json")); del rep["fingerprint"]
    json.dump(rep, open(tmp_path / "scores.json", "w"))                          # as written by an older version
    with pytest.raises(ValueError, match="no fingerprint"):
        R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, resume=True)
    os.remove(tmp_path / "scores.json")
    with pytest.raises(ValueError, match="no scores.json"):
        R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, resume=True)


def test_changed_requests_are_asked_again(tmp_path):
    """Same model, but the task now asks with another token budget: the earlier answers are not reused."""
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT)

    class Longer(Echo):
        max_new = 64
    rep = R.evaluate(PERFECT, ["echo"], str(tmp_path), registry={"echo": Longer}, backend_info=IDENT, resume=True)
    assert "reused" not in rep["tasks"]["echo"] and rep["tasks"]["echo"]["request"]["max_new"] == 64


def test_lost_replies_make_the_task_incomplete_not_official(tmp_path):
    """A backend that answers 1 of 5 requests: the other 4 are server errors, the task is incomplete, the report is not Official
    (it was 100 % and Official when the reply count was taken from the backend)."""
    one = CallableBackend(lambda convs, max_new, tools: [(convs[0][-1]["content"], True)], name="lossy")
    rep = R.evaluate(one, ["echo"], str(tmp_path), registry=REG)
    e = rep["tasks"]["echo"]
    assert e["n"] == 5 and e["outcomes"]["correct"] == 0 and e["outcomes"]["server_error"] == 5     # which 4 are lost is unknown
    assert e["status"] == "incomplete" and rep["status"] == "incomplete" and rep["result_class"] == "experimental"
    assert e["metrics"]["echo_n"] == 5 and len(read(tmp_path)[1]) == 5
    many = CallableBackend(lambda convs, max_new, tools: [("x", True)] * (len(convs) + 1), name="extra")
    rep = R.evaluate(many, ["echo"], str(tmp_path / "b"), registry=REG)
    assert rep["tasks"]["echo"]["status"] == "run_error" and rep["result_class"] == "experimental"


def test_a_scorer_that_returns_too_few_marks_is_a_scorer_failure(tmp_path):
    class Short(Echo):
        def score(self, replies):
            return {self.name: 100.0}, [True]                                    # one mark for five items
    rep = R.evaluate(PERFECT, ["echo"], str(tmp_path), registry={"echo": Short})
    assert rep["tasks"]["echo"]["status"] == "incomplete" and rep["tasks"]["echo"]["outcomes"]["scorer_error"] == 5
    assert rep["result_class"] == "experimental"


def test_resume_keeps_the_samples_of_the_other_tasks(tmp_path):
    R.evaluate(PERFECT, ["echo", "other"], str(tmp_path), registry=REG, backend_info=IDENT)
    rep = R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT, resume=True)      # only one task named
    _, rows = read(tmp_path)
    assert sorted({r["task"] for r in rows}) == ["echo", "other"] and len(rows) == 7
    assert set(rep["tasks"]) == {"echo", "other"} and rep["status"] == "complete"


def test_same_name_other_weights_without_identity_is_refused(tmp_path):
    """The case a fingerprint without an identity misses: model B is served under A's name, nobody passes a weights hash. The answers
    of A must not be reused for B, and neither run is Official."""
    a = CallableBackend(lambda convs, max_new, tools: [(c[-1]["content"], True) for c in convs], name="odyssey-chat")
    b = CallableBackend(lambda convs, max_new, tools: [("no", True) for c in convs], name="odyssey-chat")
    rep = R.evaluate(a, ["echo"], str(tmp_path), registry=REG, backend_info=dict(kind="openai"))
    assert rep["result_class"] == "experimental" and "no identity" in rep["result_class_note"]
    with pytest.raises(ValueError, match="no identity"):
        R.evaluate(b, ["echo"], str(tmp_path), registry=REG, backend_info=dict(kind="openai"), resume=True)
    forced = R.evaluate(b, ["echo"], str(tmp_path), registry=REG, backend_info=dict(kind="openai"), resume=True, resume_unverified=True)
    assert forced["result_class"] == "experimental" and forced["args"]["resume_unverified"] is True


def test_identity_needs_an_immutable_hash():
    assert R.identity(dict(kind="openai")) is None
    assert R.identity(dict(kind="openai", fingerprint={"checkpoint": "step-1000"})) is None           # a label, not a hash
    assert R.identity(dict(kind="openai", fingerprint={"note": "a" * 64})) is None                    # not a key that names weights
    assert R.identity(dict(kind="hf", revision="main")) is None                                       # a branch moves
    assert R.identity(dict(kind="hf", revision="c" * 40)) == {"commit": "c" * 40}
    assert R.identity(dict(kind="openai", weights=["d" * 64])) == {"weights": ["d" * 64]}
    assert R.identity(dict(kind="openai", fingerprint={"checkpoint": "E" * 64})) == {"checkpoint": "e" * 64}


def test_local_model_folder_weights_are_hashed(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    import hashlib
    assert R._weights(str(tmp_path)) == [hashlib.sha256(b"weights").hexdigest()]
    (tmp_path / "epode_checkpoint.json").write_text(json.dumps({"weights": [{"file": "model.safetensors", "sha256": "f" * 64}]}))
    assert R._weights(str(tmp_path)) == ["f" * 64]                                                    # the manifest is read, not the file
    assert R._weights("org/model-on-the-hub") is None


# ------------------------------------------------------------------ results that belong together, items paired by what was asked
def test_a_lost_middle_reply_does_not_shift_the_others(tmp_path):
    """The backend drops the second of five replies. Padding at the end would mark replies against the wrong items; none of the
    batch is used, and a resume asks all five again and gets 100, not 40."""
    drop2 = CallableBackend(lambda convs, max_new, tools: [(c[-1]["content"], True) for i, c in enumerate(convs) if i != 1], name="perfect")
    rep = R.evaluate(drop2, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT)
    assert rep["tasks"]["echo"]["outcomes"]["server_error"] == 5 and rep["result_class"] == "experimental"
    rep = R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT, resume=True)
    assert rep["tasks"]["echo"]["metrics"]["echo"] == 100.0 and rep["result_class"] == "official" and "reused" not in rep["tasks"]["echo"]


def test_results_of_two_runs_are_never_mixed(tmp_path, monkeypatch):
    """Model A is complete; model B starts in the same folder and its commit breaks half-way. A resume of B must not find A's samples
    under B's report (or B's under A's)."""
    A = dict(IDENT); B = dict(kind="callable", fingerprint={"checkpoint": "b" * 64})
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=A)
    real_write = R._write

    def fail_scores(path, obj):                                     # samples.jsonl of B is in place, its scores.json cannot be written
        if path.endswith("scores.json"): raise OSError("disk full")
        real_write(path, obj)
    monkeypatch.setattr(R, "_write", fail_scores)
    with pytest.raises(OSError):
        R.evaluate(WRONG, ["echo"], str(tmp_path), registry=REG, backend_info=B)
    monkeypatch.setattr(R, "_write", real_write)
    with pytest.raises(ValueError, match="not the file its scores.json was committed with"):
        R.evaluate(WRONG, ["echo"], str(tmp_path), registry=REG, backend_info=B, resume=True)
    with pytest.raises(ValueError):
        R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=A, resume=True)


def test_a_failed_samples_rename_leaves_the_earlier_results_whole(tmp_path, monkeypatch):
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT)
    before = (open(tmp_path / "scores.json").read(), open(tmp_path / "samples.jsonl").read())
    real = os.replace

    def fail_samples(src, dst):
        if str(dst).endswith("samples.jsonl"): raise OSError("rename failed")
        real(src, dst)
    monkeypatch.setattr(R.os, "replace", fail_samples)
    with pytest.raises(OSError):
        R.evaluate(WRONG, ["echo"], str(tmp_path), registry=REG, backend_info=dict(kind="callable", fingerprint={"checkpoint": "b" * 64}))
    monkeypatch.setattr(R.os, "replace", real)
    assert (open(tmp_path / "scores.json").read(), open(tmp_path / "samples.jsonl").read()) == before
    rep = R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT, resume=True)
    assert rep["tasks"]["echo"]["reused"] == 5 and rep["result_class"] == "official"


def test_answers_to_another_request_are_not_reused_after_a_failed_run(tmp_path):
    """Budget 8: 100. Budget 32: the backend fails, so the earlier records stay. Resume with budget 32: those records answered other
    requests and are not reused, so the result is the model's own at 32 (0 here), not 100."""
    R.evaluate(PERFECT, ["echo"], str(tmp_path), registry=REG, backend_info=IDENT)

    class Long(Echo):
        max_new = 32

    def boom(convs, max_new, tools):
        raise RuntimeError("backend down")
    R.evaluate(CallableBackend(boom, name="perfect"), ["echo"], str(tmp_path), registry={"echo": Long}, backend_info=IDENT)
    rep = R.evaluate(CallableBackend(lambda convs, max_new, tools: [("no", True) for c in convs], name="perfect"), ["echo"], str(tmp_path),
                     registry={"echo": Long}, backend_info=IDENT, resume=True)
    assert rep["tasks"]["echo"]["metrics"]["echo"] == 0.0 and "reused" not in rep["tasks"]["echo"]


def test_an_interrupted_resume_keeps_every_earlier_sample(tmp_path):
    R.evaluate(PERFECT, ["echo", "other"], str(tmp_path), registry=REG, backend_info=IDENT)

    class Stop(Echo):
        def load(self, n, full):
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        R.evaluate(PERFECT, ["echo", "other"], str(tmp_path), registry={"echo": Stop, "other": Other}, backend_info=IDENT, resume=True)
    rep, rows = read(tmp_path)
    assert len(rows) == 7 and rep["status"] == "aborted"
    rep = R.evaluate(PERFECT, ["echo", "other"], str(tmp_path), registry=REG, backend_info=IDENT, resume=True)
    assert rep["status"] == "complete" and rep["tasks"]["echo"]["reused"] == 5


def test_runs_on_different_items_are_not_compared(tmp_path):
    class Letters(Echo):
        words = ("u", "v", "w", "x", "y")
    R.evaluate(PERFECT, ["echo"], str(tmp_path / "a"), registry=REG, backend_info=IDENT)
    R.evaluate(WRONG, ["echo"], str(tmp_path / "b"), registry={"echo": Letters}, backend_info=IDENT)
    from epode_eval import report as RP
    md, rows = RP.compare(str(tmp_path / "a"), str(tmp_path / "b"))
    r = rows[0]
    assert r["n"] == 0 and r["diff"] is None and r["real"] is False and r["complete"] is False and "no item in common" in md


def test_an_empty_task_list_is_refused(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        R.evaluate(PERFECT, [], str(tmp_path), registry=REG, backend_info=IDENT)
    assert R.cli(["--openai", "http://127.0.0.1:9/v1", "--model", "m", "--tasks", ",", "--out", str(tmp_path / "c")]) == 1
