"""Chat tasks. Each task loads its items (messages + gold), says how many new tokens a reply may have, and scores the replies.

Every task is zero-shot and greedy; the prompt is the plain question in the model's own chat template, so no task needs few-shot
examples or a model-specific prompt. Scores are percentages; every task also reports the share of replies that ended by themselves
(_stop), that loop (_loop) and the mean reply length in tokens (_len). See docs/PROTOCOLS.md for the exact rules and sample sizes.

score(replies) returns (metrics, marks) or (metrics, marks, info). marks has one entry per item: True / False, or None for an item
without a mark. info may hold "scorer_error" (indices of items whose checker failed; they count against the score and make the task
incomplete) and "correct" (the per-item result where it differs from marks).
"""
import glob, json, os, random, re
from concurrent.futures import ThreadPoolExecutor
from . import scoring as S

SEED = 20261222
REGISTRY = {}


def task(name):
    def deco(cls):
        cls.name = name; REGISTRY[name] = cls; return cls
    return deco


def _ld(*a, **k):
    """datasets.load_dataset. Remote dataset code is never run implicitly: only a task that names its script dataset passes
    trust_remote_code=True, together with the commit of the script that was read (an implicit prompt would wait on a timer and fire
    later, in the middle of another task)."""
    if k.get("trust_remote_code") and not k.get("revision"): raise ValueError("a script dataset needs a fixed revision (commit hash)")
    from datasets import load_dataset
    return load_dataset(*a, **k)


def pct(marks):
    """Share of True among the marks, in percent. An item whose checker failed (None) counts as not correct."""
    return round(100 * sum(m is True for m in marks) / len(marks), 2)


def _jsonl(repo, filename):
    """Rows of a jsonl file of a dataset repository, read directly (some `datasets` versions cannot decode JSON-typed columns)."""
    try:
        from huggingface_hub import hf_hub_download
        return [json.loads(l) for l in open(hf_hub_download(repo, filename, repo_type="dataset")) if l.strip()]
    except Exception:
        return None


def U(text): return [{"role": "user", "content": text}]


def mc_prompt(q, opts):
    return q.strip() + "\n\nAnswer choices:\n" + "\n".join(f"({'ABCDEFGHIJ'[i]}) {o}" for i, o in enumerate(opts))


class Task:
    max_new = 512
    multi_turn = False

    def __init__(self, n=None, full=False):
        self.items = self.load(n, full)

    def score(self, replies):
        raise NotImplementedError


@task("ifeval")
class IFEval(Task):
    """541 prompts of google/IFEval; prompt-level and instruction-level strict accuracy with the official checkers (lm-eval's copy)."""
    max_new = 1024

    def load(self, n, full):
        rows = _jsonl("google/IFEval", "ifeval_input_data.jsonl") or list(_ld("google/IFEval", split="train"))
        return [dict(messages=U(r["prompt"]), meta=dict(prompt=r["prompt"], ids=r["instruction_id_list"], kwargs=r["kwargs"])) for r in rows]

    def score(self, replies):
        from lm_eval.tasks.ifeval import instructions_registry as IR
        pl, il = [], []
        for it, t in zip(self.items, replies):
            ok = []
            for iid, kw in zip(it["meta"]["ids"], it["meta"]["kwargs"]):
                try:
                    inst = IR.INSTRUCTION_DICT[iid](iid); inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
                    a = inst.get_instruction_args()
                    if a and "prompt" in a: inst.build_description(prompt=it["meta"]["prompt"])
                    ok.append(bool(t.strip() and inst.check_following(t)))
                except Exception as e:                # a checker that raises is not a broken instruction: no mark, and the task is incomplete
                    S.issue("scorer_error", f"{iid}: {type(e).__name__}"); ok.append(None)
            pl.append(False if False in ok else (None if None in ok else True)); il += ok
        return dict(ifeval=pct(pl), ifeval_inst=pct(il)), pl, dict(scorer_error=[i for i, m in enumerate(pl) if m is None])


class _Math(Task):
    def score(self, replies):
        m = [S.math_correct(t, it["gold"]) for it, t in zip(self.items, replies)]
        return {self.name: round(100 * sum(m) / len(m), 2)}, m


@task("gsm8k")
class GSM8K(_Math):
    """openai/gsm8k test: the first 500 problems (all 1,319 with --full); final answer (last boxed value, else last number) vs gold."""
    def load(self, n, full):
        d = _ld("openai/gsm8k", "main", split="test"); k = len(d) if full else min(n or 500, len(d))
        return [dict(messages=U(r["question"]), gold=r["answer"].split("####")[-1].strip().replace(",", "")) for r in d.select(range(k))]


@task("gsm_plus")
class GSMPlus(_Math):
    """qintongli/GSM-Plus test (perturbed GSM8K problems): a seeded sample of 600 (all with --full)."""
    def load(self, n, full):
        d = [r for r in _ld("qintongli/GSM-Plus", split="test") if r["answer"] not in (None, "None", "")]
        d = d if full else random.Random(SEED).sample(d, min(n or 600, len(d)))
        return [dict(messages=U(r["question"]), gold=str(r["answer"]).replace(",", "")) for r in d]


@task("math500")
class MATH500(_Math):
    """HuggingFaceH4/MATH-500; last boxed value checked with math_verify."""
    max_new = 768

    def load(self, n, full):
        return [dict(messages=U(r["problem"]), gold=r["answer"]) for r in _ld("HuggingFaceH4/MATH-500", split="test")]


def _code_marks(name, programs):
    """Run every program; a program that could not be started has no mark (scorer_error), a program stopped at the time limit fails."""
    with ThreadPoolExecutor(16) as ex: out = list(ex.map(S.run_program, programs))
    mk = [None if o == "runner_error" else o == "pass" for o in out]
    return ({name: pct(mk), f"{name}_timeout": round(100 * out.count("timeout") / len(out), 2)}, mk,
            dict(scorer_error=[i for i, o in enumerate(out) if o == "runner_error"]))


@task("humaneval")
class HumanEval(Task):
    """openai/openai_humaneval asked as a chat request; the reply's code block is run against the official tests."""
    max_new = 768

    def load(self, n, full):
        d = _ld("openai/openai_humaneval", split="test")
        return [dict(messages=U("Complete the following Python function. Reply with the full function in one Python code block.\n\n```python\n" + r["prompt"].rstrip() + "\n```"),
                     meta=dict(prompt=r["prompt"], test=r["test"], entry=r["entry_point"])) for r in d]

    def score(self, replies):
        def prog(it, t):
            code = S.code_block(t); m = it["meta"]
            if not re.search(rf"def\s+{re.escape(m['entry'])}\s*\(", code): code = m["prompt"] + "\n" + code
            return code + "\n\n" + m["test"] + f"\n\ncheck({m['entry']})\n"
        return _code_marks("humaneval", [prog(it, t) for it, t in zip(self.items, replies)])


@task("mbpp")
class MBPP(Task):
    """google-research-datasets/mbpp (full) test, 500 problems; the asserts are shown in the prompt and run against the reply's code."""
    max_new = 640

    def load(self, n, full):
        d = _ld("google-research-datasets/mbpp", "full", split="test")
        return [dict(messages=U(r["text"] + " Your code should pass these tests:\n\n" + "\n".join(r["test_list"])), meta=dict(tests=r["test_list"])) for r in d]

    def score(self, replies):
        progs = [S.code_block(t) + "\n\n" + "\n".join(it["meta"]["tests"]) + "\n" for it, t in zip(self.items, replies)]
        return _code_marks("mbpp", progs)


class _MC(Task):
    max_new = 256

    def score(self, replies):
        mk = [S.letter(t) == it["gold"] for it, t in zip(self.items, replies)]
        return {self.name: round(100 * sum(mk) / len(mk), 2)}, mk


@task("mmlu")
class MMLU(_MC):
    """cais/mmlu test, a seeded sample of 1,200 questions (all 14,042 with --full), zero-shot, letter extracted from the reply."""
    def load(self, n, full):
        d = list(_ld("cais/mmlu", "all", split="test")); d = d if full else random.Random(SEED).sample(d, min(n or 1200, len(d)))
        return [dict(messages=U(mc_prompt(r["question"], r["choices"])), gold="ABCD"[r["answer"]], meta=dict(subject=r.get("subject"))) for r in d]


LOGIQA_REV = "c1eee1b2fd0ddc87777e36490f7ad54d0b97d141"      # EleutherAI/logiqa loader script as read on 2026-12-24 (last changed 2023-11-02)


@task("logiqa")
class LogiQA(_MC):
    """EleutherAI/logiqa test (651 logical-reasoning questions)."""
    def load(self, n, full):
        return [dict(messages=U(mc_prompt(r["context"].strip() + "\n\n" + r["question"].strip(), [o.strip() for o in r["options"]])), gold=str(r["label"]).strip().upper())
                for r in _ld("EleutherAI/logiqa", split="test", trust_remote_code=True, revision=LOGIQA_REV)]      # a script dataset


@task("ceval")
class CEval(_MC):
    """ceval/ceval-exam validation sets of all 52 subjects, a seeded sample of 600, asked in Chinese."""
    max_new = 128

    def load(self, n, full):
        from datasets import get_dataset_config_names
        d = []
        for c in sorted(get_dataset_config_names("ceval/ceval-exam")): d += list(_ld("ceval/ceval-exam", c, split="val"))
        d = d if full else random.Random(SEED).sample(d, min(n or 600, len(d)))
        return [dict(messages=U(r["question"].strip() + "\n\nA. " + str(r["A"]) + "\nB. " + str(r["B"]) + "\nC. " + str(r["C"]) + "\nD. " + str(r["D"]) + "\n\n请直接回答正确选项的字母。"),
                     gold=r["answer"].strip()) for r in d]

    def score(self, replies):
        def z(a):
            m = re.search(r"(?:答案|选项|选择|选)[是为：:\s]*[（(]?([A-D])", a) or re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", a); return m.group(1) if m else None
        mk = [z(t) == it["gold"] for it, t in zip(self.items, replies)]
        return dict(ceval=round(100 * sum(mk) / len(mk), 2)), mk


@task("open")
class OpenPrompts(Task):
    """Open-ended prompts for reply hygiene: natural stop rate, loop rate, length, reply in the prompt's language. Default: 200 AlpacaEval instructions (seeded);
    EPODE_EVAL_OPEN=FILE.jsonl ({"prompt"} rows) uses your own set (ours adds 100 held-out Chinese prompts)."""
    max_new = 768

    def load(self, n, full):
        f = os.environ.get("EPODE_EVAL_OPEN")
        if f: rows = [json.loads(l) for l in open(f)]; return [dict(messages=U(r.get("prompt") or r["messages"][0]["content"])) for r in rows][:n or None]
        from huggingface_hub import hf_hub_download
        en = [r["instruction"] for r in json.load(open(hf_hub_download("tatsu-lab/alpaca_eval", "alpaca_eval.json", repo_type="dataset")))]
        random.Random(1220).shuffle(en)
        return [dict(messages=U(t)) for t in en[:n or 200]]

    def score(self, replies):
        """Besides stop / loop / length (computed by the runner): open_lang_match = share of replies in the prompt's language, over the
        prompts that are clearly English or Chinese (an English question answered in Chinese is a failure)."""
        from . import scoring as S
        mk = [S.same_language(it["messages"][-1]["content"], t) for it, t in zip(self.items, replies)]
        ok = [m for m in mk if m is not None]
        return (dict(open_lang_match=round(100 * sum(ok) / len(ok), 2), open_lang_n=len(ok)) if ok else {}), mk


@task("ifbench")
class IFBench(Task):
    """allenai/IFBench_test (300 prompts, 58 new constraint types), checkers of github.com/allenai/IFBench (EPODE_EVAL_IFBENCH = its
    clone). Prompt-level strict and loose accuracy."""
    max_new = 1024

    def load(self, n, full):
        import sys
        sys.path.insert(0, os.environ.get("EPODE_EVAL_IFBENCH", "IFBench"))
        from ifbench import instructions_registry as IR
        self.reg = IR.INSTRUCTION_DICT
        local = os.path.join(os.environ.get("EPODE_EVAL_IFBENCH", "IFBench"), "data", "IFBench_test.jsonl")
        d = [json.loads(l) for l in open(local) if l.strip()] if os.path.exists(local) else (_jsonl("allenai/IFBench_test", "IFBench_test.jsonl") or list(_ld("allenai/IFBench_test", split="train")))
        return [dict(messages=U(r["prompt"]), meta=dict(prompt=r["prompt"], ids=r["instruction_id_list"], kwargs=r["kwargs"])) for r in d]

    def score(self, replies):
        from .if_checks import follows, variants
        def loose(it, t):
            got = [follows(self.reg, it["meta"]["ids"], it["meta"]["kwargs"], it["meta"]["prompt"], v) for v in variants(t)]
            return True if True in got else (None if None in got else False)
        st = [follows(self.reg, it["meta"]["ids"], it["meta"]["kwargs"], it["meta"]["prompt"], t) for it, t in zip(self.items, replies)]
        lo = [loose(it, t) for it, t in zip(self.items, replies)]
        # the marks are the strict ones, the headline metric's: its interval and the paired comparison use exactly them
        return dict(ifbench=pct(st), ifbench_loose=pct(lo)), st, dict(scorer_error=[i for i, (a, b) in enumerate(zip(st, lo)) if a is None or b is None])


@task("multi_if")
class MultiIF(Task):
    """facebook/Multi-IF: three-turn conversations whose constraints accumulate; a seeded sample of 150 English + 150 Chinese
    conversations; checkers of github.com/facebookresearch/Multi-IF (EPODE_EVAL_MULTIIF = its clone). Per language: prompt-level
    strict accuracy per turn, averaged over the three turns. Each turn is answered given the model's own earlier replies."""
    max_new = 768
    multi_turn = True

    def load(self, n, full):
        from .if_checks import load_multi_if
        self.reg, rows = load_multi_if(os.environ.get("EPODE_EVAL_MULTIIF", "Multi-IF"), n or 150)
        return rows

    def run(self, backend):
        from .if_checks import follows
        """A turn whose request failed (error) or whose checker raised (None) counts as not followed; the record keeps which it was."""
        hist = [[] for _ in self.items]; ok = [[None] * 3 for _ in self.items]; reps = [[] for _ in self.items]; err = [None] * len(self.items)
        for t in range(3):
            for h, r in zip(hist, self.items): h.append({"role": "user", "content": r["turns"][t]["user"]})
            got = backend.chat(hist, self.max_new)
            for i, (h, r, x) in enumerate(zip(hist, self.items, got)):
                tr = r["turns"][t]; o = x.text; err[i] = err[i] or getattr(x, "error", None)
                ok[i][t] = False if getattr(x, "error", None) else follows(self.reg, tr["ids"], tr["kwargs"], tr["user"], o)
                h.append({"role": "assistant", "content": o if o.strip() else "."}); reps[i].append(o)
        res = {}
        for lang in ("en", "zh"):
            idx = [i for i, r in enumerate(self.items) if r["lang"] == lang]
            if not idx: continue
            per = [100 * sum(ok[i][t] is True for i in idx) / len(idx) for t in range(3)]
            res[f"multi_if_{lang}"] = round(sum(per) / 3, 2); res[f"multi_if_{lang}_turns"] = [round(x, 1) for x in per]
        return res, [dict(lang=r["lang"], ok=o, replies=rp, error=e) for r, o, rp, e in zip(self.items, ok, reps, err)]


@task("bfcl")
class BFCL(Task):
    """Berkeley Function-Calling Leaderboard v3, single-turn AST categories: simple 400, multiple 200, parallel 200, parallel_multiple
    200, irrelevance 240 (no listed function fits: the right reply calls nothing). Functions are passed as `tools` (the model's own
    tool template, or the server's native tool calling). Calls are read from native tool_calls or from <tool_call> JSON blocks
    (Hermes / Qwen format). Matching follows the leaderboard's AST checker."""
    max_new = 384

    def load(self, n, full):
        from .bfcl import load_items
        return load_items(os.environ.get("EPODE_EVAL_BFCL"))

    def tools(self):
        return [it["tools"] for it in self.items]

    def score(self, replies, tool_calls=None):
        from .bfcl import score
        return score(self.items, replies, tool_calls)


def qa_task(path, name="qa", max_new=64):
    """A task made from a JSONL file of {"question", "answer"} rows (optional "id"): the reply is correct when it contains the answer
    (case and surrounding spaces ignored). For a quick check of a model on your own questions; it is not a benchmark."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    bad = [i for i, r in enumerate(rows) if not isinstance(r.get("question"), str) or not isinstance(r.get("answer"), str)]
    if bad:
        raise ValueError(f"{path}: rows {bad[:5]} need a string 'question' and a string 'answer'")

    class QA(Task):
        def load(self, n, full):
            return [dict(messages=U(r["question"]), gold=r["answer"], meta=dict(id=r.get("id", i))) for i, r in enumerate(rows)]

        def score(self, replies):
            marks = [it["gold"].strip().lower() in t.lower() for it, t in zip(self.items, replies)]
            return {name: pct(marks)}, marks
    QA.name, QA.max_new, QA.official = name, max_new, False      # your own questions: never an Official result
    return QA


ALL = ["ifeval", "ifbench", "multi_if", "gsm8k", "gsm_plus", "math500", "humaneval", "mbpp", "mmlu", "ceval", "logiqa", "bfcl", "open"]
