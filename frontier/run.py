#!/usr/bin/env python3
"""python frontier/run.py TASK[,TASK] OUT_DIR [--data DIR] [--url URL] [--model NAME] [--limit N] [--workers N]: frontier benchmarks
for a chat model behind an OpenAI-compatible server (for Epode models: vLLM with the Epode plugin, see epode-inference). Greedy,
zero-shot, the model's own chat template; 256 requests in flight by default. Data: python frontier/fetch.py DIR first.

  olympiad   OlympiadBench, open-ended maths, English, competition level (674); answer in \\boxed{}, scored with math_verify
  simpleqa   SimpleQA (4,326 short factual questions); APPROXIMATE grading without an LLM judge: correct = a normalised gold answer
             appears in the reply, abstained = the reply declines; the rest counts as incorrect
  hle        Humanity's Last Exam, text-only questions; multiple choice by the stated letter, exact-match by normalised string
             (APPROXIMATE for exact-match answers, which the official harness grades with an LLM judge)
  lcb        LiveCodeBench release_v6, problems dated 2025-01-01 or later; stdin programs and LeetCode-style functions are run
             against all public and private tests (6 s per test, separate processes)
  aime       AIME 2024 and 2025 (30 + 30), answer in \\boxed{}, exact integer match
Writes OUT_DIR/TASK.json (scores, n, request_errors, complete) and OUT_DIR/TASK.samples.jsonl. A request that still fails after its
retries is counted in request_errors (it is not a wrong answer); the run then exits with status 2 unless --allow-errors is given."""
import argparse, base64, concurrent.futures as cf, json, os, pickle, re, subprocess, sys, tempfile, time, zlib
import requests
from datasets import load_from_disk

ap = argparse.ArgumentParser(); ap.add_argument("tasks"); ap.add_argument("out")
ap.add_argument("--data", default="data", help="folder written by fetch.py")
ap.add_argument("--url", default="http://127.0.0.1:8000/v1"); ap.add_argument("--model", default="odyssey-chat")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=256)
ap.add_argument("--allow-errors", action="store_true", help="exit with status 0 even if requests failed (the counts are written either way)")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); D = A.data


def chat(msgs, max_tokens):
    for t in range(3):
        try:
            r = requests.post(A.url + "/chat/completions", timeout=900, json=dict(model=A.model, messages=msgs, max_tokens=max_tokens,
                              temperature=0.0, stop_token_ids=[9, 0, 4], skip_special_tokens=True))
            c = r.json()["choices"][0]; return c["message"]["content"] or "", c.get("finish_reason")
        except Exception as e:
            err = repr(e); time.sleep(2)
    return "", "error:" + err[:80]


def run_all(items, max_tokens):
    with cf.ThreadPoolExecutor(A.workers) as ex:
        return list(ex.map(lambda it: chat(it["messages"], max_tokens), items))


def boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
    return t[i + 7:j - 1] if d == 0 else None


def norm(s):
    s = s.lower()
    s = re.sub(r"[\u2018\u2019\u201c\u201d\"'`]", "", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff%.]+", " ", s)
    return " ".join(s.split())


def task_olympiad():
    ds = load_from_disk(f"{D}/olympiad")["train"]
    items = []
    for r in ds:
        q = r["question"] if not r.get("context") else r["context"] + "\n\n" + r["question"]
        items.append(dict(gold=r["final_answer"], messages=[{"role": "user", "content": q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]))
    if A.limit: items = items[:A.limit]
    outs = run_all(items, 2048)
    from math_verify import parse, verify
    rows, ok = [], 0
    for it, (txt, fin) in zip(items, outs):
        a = boxed(txt); good = False
        if a is not None:
            for g in it["gold"]:
                try:
                    if verify(parse("$" + g.strip("$") + "$"), parse("$" + a + "$")): good = True; break
                except Exception: pass
        ok += good; rows.append(dict(gold=it["gold"], pred=a, ok=good, finish=fin, reply=txt[-1500:]))
    return dict(accuracy=round(100 * ok / len(items), 2), n=len(items), no_boxed=sum(r["pred"] is None for r in rows)), rows


ABST = re.compile(r"\b(i (do not|don't|cannot|can't) (know|find|recall|provide|answer)|i'm not sure|i am not sure|unknown|no information|not able to (find|determine))", re.I)


def task_simpleqa():
    ds = load_from_disk(f"{D}/simpleqa")["test"]
    items = [dict(gold=r["answer"], messages=[{"role": "user", "content": r["problem"]}]) for r in ds]
    if A.limit: items = items[:A.limit]
    outs = run_all(items, 256)
    rows, c, ab = [], 0, 0
    for it, (txt, fin) in zip(items, outs):
        g, t = norm(it["gold"]), norm(txt)
        good = bool(g) and (f" {g} " in f" {t} ")
        abst = (not good) and bool(ABST.search(txt))
        c += good; ab += abst; rows.append(dict(gold=it["gold"], ok=good, abstained=abst, finish=fin, reply=txt[:600]))
    n = len(items); att = n - ab
    return dict(correct=round(100 * c / n, 2), abstained=round(100 * ab / n, 2), correct_given_attempted=round(100 * c / max(1, att), 2), n=n,
                grading="approximate: normalised gold answer contained in the reply (no LLM judge)"), rows


HLE_SYS = ("Your response should be in the following format:\nExplanation: {your explanation for your answer choice}\n"
           "Answer: {your chosen answer}\nConfidence: {your confidence score between 0% and 100% for your answer}")


def task_hle():
    ds = load_from_disk(f"{D}/hle")["test"]
    items = []
    for r in ds:
        if r.get("image"): continue
        items.append(dict(kind=r["answer_type"], gold=r["answer"], cat=r.get("category"),
                          messages=[{"role": "system", "content": HLE_SYS}, {"role": "user", "content": r["question"]}]))
    if A.limit: items = items[:A.limit]
    outs = run_all(items, 1024)
    rows, ok, mc_ok, mc_n = [], 0, 0, 0
    LET = re.compile(r"(?:answer|correct (?:option|choice))\s*(?:is|:)[^A-Za-z\n]{0,14}\(?([A-Za-z])\)?(?![A-Za-z])|\\boxed\{\(?([A-Za-z])\)?\}", re.I)
    for it, (txt, fin) in zip(items, outs):
        m = re.findall(r"Answer:\s*(.+)", txt); pred = m[-1].strip() if m else ""
        if it["kind"] == "multipleChoice":
            mc_n += 1; pl = re.match(r"\(?([A-Za-z])\)?(?:[.):\s]|$)", pred); p1 = pl.group(1) if pl else None
            if p1 is None:                                  # the reply did not use the requested format: last explicit "the answer is X"
                mm = None
                for mm in LET.finditer(txt): pass
                p1 = next((g for g in mm.groups() if g), None) if mm else None
            good = bool(p1) and p1.upper() == it["gold"].strip().upper()[:1]; pred = pred or (p1 or "")
            mc_ok += good
        else:
            if not pred:
                b = boxed(txt); lines = [l for l in txt.strip().splitlines() if l.strip()]
                pred = b if b is not None else (lines[-1] if lines else "")
            good = bool(pred) and norm(pred) == norm(it["gold"])
        ok += good; rows.append(dict(kind=it["kind"], cat=it["cat"], gold=it["gold"], pred=pred, ok=good, finish=fin, reply=txt[-800:]))
    n = len(items)
    return dict(accuracy=round(100 * ok / n, 2), n=n, multiple_choice=round(100 * mc_ok / max(1, mc_n), 2), n_mc=mc_n,
                grading="text-only; exact-match answers by normalised string (approximate, no LLM judge)"), rows


def lcb_tests(r):
    pub = json.loads(r["public_test_cases"])
    try: priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"].encode()))))
    except Exception:
        try: priv = json.loads(r["private_test_cases"])
        except Exception: priv = []
    return pub + priv


def code_of(txt):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", txt, re.S)
    return m[-1] if m else txt


def run_code(prog, tests, fn):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.py")
        for t in tests:
            if fn:
                args = [json.loads(x) for x in t["input"].split("\n") if x.strip()]
                src = prog + "\n\nimport json, sys\n_r = Solution()." + fn + "(*" + repr(args) + ")\nprint(json.dumps(_r))\n"
                open(p, "w").write(src)
                try: o = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=6).stdout.strip()
                except Exception: return False
                try:
                    if json.loads(o) != json.loads(t["output"]): return False
                except Exception: return False
            else:
                open(p, "w").write(prog)
                try: o = subprocess.run([sys.executable, p], input=t["input"], capture_output=True, text=True, timeout=6).stdout
                except Exception: return False
                if [x.strip() for x in o.strip().splitlines()] != [x.strip() for x in t["output"].strip().splitlines()]: return False
    return True


def task_lcb():
    ds = load_from_disk(f"{D}/lcb")["test"]
    rows_in = [r for r in ds if str(r["contest_date"]) >= "2025-01-01"]
    if A.limit: rows_in = rows_in[:A.limit]
    items = []
    for r in rows_in:
        fn = None
        if r["starter_code"].strip():
            m = re.search(r"def (\w+)\(self", r["starter_code"]); fn = m.group(1) if m else None
            q = (r["question_content"] + "\n\nComplete this code and return the whole solution in one Python code block:\n```python\n"
                 + r["starter_code"] + "\n```")
        else:
            q = r["question_content"] + "\n\nWrite a Python 3 program that reads from standard input and writes to standard output. Return it in one Python code block."
        items.append(dict(fn=fn, diff=r["difficulty"], tests=lcb_tests(r), messages=[{"role": "user", "content": q}]))
    outs = run_all(items, 2048)
    with cf.ProcessPoolExecutor(64) as ex:
        res = list(ex.map(run_code, [code_of(t) for t, _ in outs], [it["tests"] for it in items], [it["fn"] for it in items]))
    rows, by = [], {}
    for it, (txt, fin), good in zip(items, outs, res):
        rows.append(dict(diff=it["diff"], ok=good, finish=fin, n_tests=len(it["tests"]))); by.setdefault(it["diff"], []).append(good)
    n = len(items)
    return dict(pass1=round(100 * sum(res) / n, 2), n=n, by_difficulty={k: [round(100 * sum(v) / len(v), 2), len(v)] for k, v in by.items()},
                window="contest_date >= 2025-01-01, release_v6"), rows


def task_aime():
    import pandas as pd
    items = []
    for name in ("aime24", "aime25"):
        ds = load_from_disk(f"{D}/{name}")
        sp = list(ds.keys())[0]
        for r in ds[sp]:
            q = r.get("problem") or r.get("Problem") or r.get("question"); a = str(r.get("answer") or r.get("Answer")).strip()
            items.append(dict(year=name, gold=a, messages=[{"role": "user", "content": q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]))
    outs = run_all(items, 3500)
    rows, by = [], {}
    for it, (txt, fin) in zip(items, outs):
        a = boxed(txt); good = a is not None and a.strip().lstrip("0") == it["gold"].lstrip("0")
        rows.append(dict(year=it["year"], gold=it["gold"], pred=a, ok=good, finish=fin)); by.setdefault(it["year"], []).append(good)
    return dict(by_year={k: [round(100 * sum(v) / len(v), 2), len(v)] for k, v in by.items()}, n=len(items)), rows


failed_tasks = []
for task in A.tasks.split(","):
    t0 = time.time(); res, rows = globals()["task_" + task]()
    # a request that failed after its retries has finish "error:..." and an empty reply; it is counted here, apart from wrong answers
    res["request_errors"] = sum(str(r.get("finish") or "").startswith("error:") for r in rows); res["complete"] = res["request_errors"] == 0
    if not res["complete"]: failed_tasks.append(task)
    res["seconds"] = round(time.time() - t0); print(task, json.dumps(res), flush=True)
    json.dump(res, open(f"{A.out}/{task}.json", "w"), indent=1)
    with open(f"{A.out}/{task}.samples.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
if failed_tasks:
    print("NOT COMPLETE (failed requests): " + ", ".join(failed_tasks), flush=True)
    if not A.allow_errors: sys.exit(2)
