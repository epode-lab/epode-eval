"""Answer extraction and checking shared by the tasks. Every rule is written out so that two models are scored identically."""
import os, re, subprocess, sys, tempfile

NUM = re.compile(r"-?\d[\d,]*\.?\d*")
PASS = "__EPODE_EVAL_PASS__"


def last_boxed(s):
    """Content of the last \\boxed{...} (balanced braces), or None."""
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(s) and d:
        d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if d == 0 else None


def final_answer(text):
    """The final answer of a maths reply: the last boxed value, else the last number."""
    b = last_boxed(text)
    if b is not None: return b
    nums = NUM.findall(text.replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def math_correct(text, gold):
    """Equivalence of the final answer with the gold answer by math_verify (lenient: 1/2 = 0.5, \\frac{1}{2}); exact string match if
    math_verify is not installed or fails to parse."""
    a = final_answer(text)
    if a is None: return False
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + str(gold) + "$"), parse("$" + a + "$")))
    except Exception:
        return str(gold).strip().replace(",", "") == a.strip()


def script(text):
    """'zh' when Chinese characters make up more than 30 % of the letters, 'en' when under 5 %, else None (mixed or no letters)."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text)); lat = len(re.findall(r"[A-Za-z]", text))
    if cjk + lat == 0: return None
    r = cjk / (cjk + lat)
    return "zh" if r > 0.3 else ("en" if r < 0.05 else None)


def same_language(prompt, reply):
    """True / False when the prompt is clearly English or Chinese: does the reply use the prompt's language? None otherwise. An English
    prompt fails if the reply is mostly Chinese; a Chinese prompt fails if the reply has almost no Chinese (code is allowed either way)."""
    lp = script(prompt)
    if lp is None: return None
    lr = script(reply)
    return not ((lp == "en" and lr == "zh") or (lp == "zh" and lr == "en"))


def loops(text):
    """A reply loops when a line of more than 10 characters occurs three times, or three 12-word windows repeat."""
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 10]
    if lines and max(lines.count(l) for l in lines) >= 3: return True
    w = text.split(); grams = [" ".join(w[i:i + 12]) for i in range(0, max(0, len(w) - 12))]
    return len(grams) > 0 and len(grams) - len(set(grams)) >= 3


_ANS = re.compile(r"(?:answer|correct (?:option|choice))\s*(?:is|:)[^A-Za-z\n]{0,14}(?:\\boxed\{)?\(?([A-J])\)?(?![A-Za-z])|\\boxed\{\(?([A-J])\)?\}|答案[是为：:\s]*[（(]?([A-J])")


def letter(text):
    """The chosen option of a multiple-choice reply: the LAST explicit statement ("the answer is (C)", "Answer: C", "the correct option
    is C", boxed C, "答案是 C"); else the first "(C)"; else the last standalone capital A-J of the last non-empty line. A first-match rule
    would read the article "A" or the pronoun "I" of a reasoning text as the answer."""
    m = None
    for m in _ANS.finditer(text): pass
    if m: return next(g for g in m.groups() if g)
    p = re.search(r"\(([A-J])\)", text)
    if p: return p.group(1)
    lines = [l for l in text.strip().splitlines() if l.strip()]
    s = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z'’])", lines[-1]) if lines else []
    return s[-1] if s else None


def code_block(reply):
    """The longest fenced Python block of a reply, else the whole reply."""
    b = re.findall(r"```(?:python|py)?\n(.*?)```", reply, re.S)
    return max(b, key=len) if b else reply


def run_tests(program, timeout=10):
    """Run program (solution + tests) in a fresh `python -I` in a temporary directory. Passed only if the process exits with 0 AND prints the
    sentinel appended after the tests, so a solution cannot pass by calling sys.exit(0) or os._exit(0) before the tests run.
    Not a security sandbox: run untrusted code only in a throw-away container."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "prog.py")
        with open(p, "w") as f: f.write(program + f"\n\nprint({PASS!r})\n")
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, timeout=timeout, cwd=d, text=True)
            return r.returncode == 0 and PASS in r.stdout
        except Exception:
            return False
