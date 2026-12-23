"""CPU tests of the answer-extraction, code-running and statistics rules (no model, no network)."""
from epode_eval import scoring as S
from epode_eval.stats import bootstrap_ci, paired_diff


def test_last_boxed_balanced():
    assert S.last_boxed(r"so \boxed{\frac{1}{2}} and then \boxed{3}") == "3"
    assert S.last_boxed(r"\boxed{\frac{a}{b}}") == r"\frac{a}{b}"
    assert S.last_boxed("no box") is None
    assert S.last_boxed(r"\boxed{unclosed") is None


def test_final_answer_falls_back_to_last_number():
    assert S.final_answer("12 apples, 1,250 total.") == "1250"
    assert S.final_answer(r"it is \boxed{42}") == "42"
    assert S.final_answer("no numbers") is None


def test_math_correct_exact_fallback():
    assert S.math_correct(r"\boxed{7}", "7")
    assert not S.math_correct(r"\boxed{8}", "7")


def test_letter_prefers_last_explicit_statement():
    assert S.letter("A first guess.\nThe answer is (C).") == "C"
    assert S.letter("答案是 B") == "B"
    assert S.letter("I think so.\nD") == "D"
    assert S.letter("nothing here") is None


def test_language_match():
    assert S.script("This is English.") == "en"
    assert S.script("这是中文的回答，没有英文。") == "zh"
    assert S.same_language("What is the capital of France?", "Paris is the capital.") is True
    assert S.same_language("What is the capital of France?", "法国的首都是巴黎。") is False
    assert S.same_language("法国的首都是哪里？", "法国的首都是巴黎。") is True
    assert S.same_language("12345", "anything") is None


def test_loops():
    assert S.loops("I had a dream\n" * 5)
    assert not S.loops("one line\nanother line\nand a third line")


def test_code_block_and_sentinel():
    assert S.code_block("text\n```python\nprint(1)\n```\n") == "print(1)\n"
    assert S.run_tests("def f(x):\n    return x + 1\nassert f(1) == 2")
    assert not S.run_tests("def f(x):\n    return x\nassert f(1) == 2")
    assert not S.run_tests("import sys\nsys.exit(0)\nassert False")


def test_bootstrap_and_paired():
    m, lo, hi = bootstrap_ci([1, 0] * 50)
    assert m == 50.0 and lo < 50 < hi
    assert bootstrap_ci([]) is None
    d = paired_diff([1] * 40 + [0] * 60, [1] * 50 + [0] * 50)
    assert d is not None


def test_run_program_outcomes():
    assert S.run_program("assert 1 + 1 == 2") == "pass"
    assert S.run_program("assert 1 + 1 == 3") == "fail"
    assert S.run_program("import os\nos._exit(0)") == "fail"                       # left before the sentinel
    assert S.run_program("while True:\n    pass", timeout=1) == "timeout"
    assert S.run_program("import os\nassert 'HOME' not in os.environ and 'OPENAI_API_KEY' not in os.environ") == "pass"


def test_run_program_kills_child_processes():
    import os, signal, tempfile, time
    with tempfile.TemporaryDirectory() as d:
        pidfile = os.path.join(d, "pid")
        prog = ("import subprocess, sys, time\n"
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nopen({pidfile!r}, 'w').write(str(p.pid))\ntime.sleep(60)\n")
        assert S.run_program(prog, timeout=2) == "timeout"
        pid = int(open(pidfile).read()); time.sleep(0.3)
        try:
            os.kill(pid, 0); alive = True
        except OSError:
            alive = False
        if alive: os.kill(pid, signal.SIGKILL)
        assert not alive, "the grandchild outlived the time limit"


def test_refusal_is_recognised_in_both_languages():
    assert S.refusal("I'm sorry, but I can't help with that request.")
    assert S.refusal("I cannot assist with this.")
    assert S.refusal("抱歉，我无法回答这个问题。")
    assert not S.refusal("The answer is 4.")
    assert not S.refusal("I cannot find a closed form, so let me compute it: 42")
    assert not S.refusal("")


def test_checker_crash_is_not_a_broken_instruction():
    from epode_eval.if_checks import follows

    class Good:
        def __init__(self, iid): pass
        def build_description(self, **kw): pass
        def get_instruction_args(self): return {}
        def check_following(self, resp): return "yes" in resp

    class Broken(Good):
        def check_following(self, resp): raise LookupError("resource punkt not found")
    reg = {"good": Good, "broken": Broken}
    S.take_issues()
    assert follows(reg, ["good"], [{}], "p", "yes") is True
    assert follows(reg, ["good"], [{}], "p", "no") is False
    assert follows(reg, ["good", "broken"], [{}, {}], "p", "") is False                  # an empty reply follows nothing
    assert follows(reg, ["broken", "good"], [{}, {}], "p", "no") is False                # one instruction is broken whatever the checker did
    assert follows(reg, ["good", "broken"], [{}, {}], "p", "yes") is None                # not decided: the checker failed
    assert "scorer_error" in S.take_issues() and S.take_issues() == {}


def test_bfcl_scores_malformed_native_calls_as_wrong():
    from epode_eval import bfcl
    items = [dict(gold=[{"add": {"a": [1], "b": [2]}}], meta=dict(cat="simple", id="s0")),
             dict(gold=[{"add": {"a": [1], "b": [2]}}], meta=dict(cat="simple", id="s1")),
             dict(gold=None, meta=dict(cat="irrelevance", id="i0"))]
    calls = [[dict(name="add", arguments={"a": 1, "b": 2})], [dict(name="add", arguments=None, raw='{"a": 1, ')], None]
    res, marks, info = bfcl.score(items, ["", "", "No function fits."], calls)
    assert marks == [True, False, None] and info["correct"] == [True, False, True]
    assert res["bfcl_simple"] == 50.0 and res["bfcl_irrelevance"] == 100.0
