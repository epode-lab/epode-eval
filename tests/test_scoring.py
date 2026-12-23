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
