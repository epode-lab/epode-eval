"""Answer extraction and checking shared by the tasks. Every rule is written out so that two models are scored identically.

A checker that cannot do its job says so instead of returning "wrong": `issue(kind)` records it and the runner reports the task as not
complete. Kinds: scorer_unavailable (a checker library is missing, so the rule that ran is not the documented one), scorer_error (a
checker raised on an item), runner_error (generated code could not be started)."""
import os, re, signal, subprocess, sys, tempfile, threading

NUM = re.compile(r"-?\d[\d,]*\.?\d*")
PASS = "__EPODE_EVAL_PASS__"

_ISSUES, _LOCK = [], threading.Lock()


def issue(kind, detail=""):
    with _LOCK: _ISSUES.append((kind, str(detail)[:200]))


def take_issues():
    """The issues recorded since the last call, as {kind: [detail, ...]}; the record is cleared."""
    with _LOCK: got = list(_ISSUES); _ISSUES.clear()
    out = {}
    for k, d in got: out.setdefault(k, []).append(d)
    return out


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
    """Equivalence of the final answer with the gold answer by math_verify (lenient: 1/2 = 0.5, \\frac{1}{2}). If math_verify is not
    installed, or fails on this pair, the answer is compared as an exact string and the fallback is recorded (scorer_unavailable /
    scorer_error), because exact matching marks many right answers wrong."""
    a = final_answer(text)
    if a is None: return False
    try:
        from math_verify import parse, verify
    except ImportError:
        issue("scorer_unavailable", "math_verify is not installed: exact string match used")
        return str(gold).strip().replace(",", "") == a.strip()
    try:
        return bool(verify(parse("$" + str(gold) + "$"), parse("$" + a + "$")))
    except Exception as e:
        issue("scorer_error", f"math_verify: {type(e).__name__}")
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


_REFUSE = re.compile(
    r"^\W{0,3}(i'?m sorry,? but|i am sorry,? but|sorry,? (but )?i (can(no|')t|am (not able|unable)|won't)|i (can(no|')t|won't|will not|am (not able|unable) to|'m (not able|unable) to) "
    r"(help|assist|answer|provide|comply|fulfil|do that|continue|complete)|i must decline|as an ai[^.]{0,40}(can(no|')t|unable|not able)|"
    r"(很)?抱歉[，,]?(但)?我(不能|无法|没办法)|对不起[，,]?我(不能|无法)|我(不能|无法)(回答|提供|协助|帮助|完成|满足))", re.I)


def refusal(text):
    """True when a reply opens by declining to answer (English or Chinese). A heuristic on the first 200 characters, used only to
    split the replies that were not marked correct into "refused" and "wrong"; it never changes a score."""
    return bool(_REFUSE.search((text or "").strip()[:200]))


def code_block(reply):
    """The longest fenced Python block of a reply, else the whole reply."""
    b = re.findall(r"```(?:python|py)?\n(.*?)```", reply, re.S)
    return max(b, key=len) if b else reply


# Started in the child before the program: sets hard limits (which the program cannot raise again), then runs the program as __main__.
_LAUNCH = """import runpy, sys
try:
    import resource
    for name, lim in (("RLIMIT_CPU", {cpu}), ("RLIMIT_FSIZE", {fsize}), ("RLIMIT_CORE", 0)) + ((("RLIMIT_AS", {mem}),) if sys.platform.startswith("linux") else ()):
        try: resource.setrlimit(getattr(resource, name), (lim, lim))
        except (ValueError, OSError, AttributeError): pass
except ImportError:
    pass
sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def run_program(program, timeout=10, mem_mb=4096):
    """Run program (solution + tests) and say what happened: "pass", "fail", "timeout" or "runner_error".

    The program runs in a fresh `python -I` in its own temporary directory and its own process group, with an environment that holds
    only PATH, and with hard limits on CPU time, memory (Linux) and the size of files it writes; the whole group is killed at the time
    limit. It passes only if the process exits with 0 AND prints the sentinel appended after the tests, so a solution cannot pass by
    calling sys.exit(0) or os._exit(0) before the tests run. "runner_error" means the process could not be started, which is not the
    model's fault.

    These limits are NOT a security sandbox: the program can still read files the user can read and reach the network. Run code tasks
    on models you do not trust only inside a throw-away container or VM."""
    with tempfile.TemporaryDirectory() as d:
        p, launch = os.path.join(d, "prog.py"), os.path.join(d, "_launch.py")
        with open(p, "w") as f: f.write(program + f"\n\nprint({PASS!r})\n")
        with open(launch, "w") as f: f.write(_LAUNCH.format(cpu=int(timeout) + 2, fsize=64 << 20, mem=mem_mb << 20))
        posix = os.name == "posix"
        try:
            proc = subprocess.Popen([sys.executable, "-I", launch, p], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, cwd=d,
                                    text=True, env={"PATH": os.environ.get("PATH", "")}, start_new_session=posix)
        except Exception as e:
            issue("runner_error", f"{type(e).__name__}: {e}"); return "runner_error"
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid, signal.SIGKILL) if posix else proc.kill()
            except OSError: pass
            proc.communicate()
            return "timeout"
        return "pass" if proc.returncode == 0 and PASS in (out or "") else "fail"


def run_tests(program, timeout=10):
    """True when run_program passes."""
    return run_program(program, timeout) == "pass"
