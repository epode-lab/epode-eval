"""Command line:  python -m epode_eval.run (--hf PATH | --openai URL --model NAME) --tasks a,b,c|all --out DIR [--limit N] [--full]

Writes DIR/scores.json (the report: every metric, sample sizes, seconds, and what happened to every item) and DIR/samples.jsonl (every
prompt, reply, mark and outcome), committed together at the end or when interrupted (DIR/progress.json while the run goes), and
prints one line per task. --limit N caps each task at N items (quick checks); --full uses the
full test sets where the default is a seeded sample.

Every item ends in exactly one outcome, and the report counts them per task:

    correct, wrong, refused, empty      the model answered (refused: it declined; empty: it returned nothing); these are scored
    timeout, server_error               the request failed, so there is no answer
    scorer_error                        the checker failed on the item
    unscored                            the task gives this item no mark (for example a prompt in no clear language)

A task is complete when its data loaded, the backend answered every item and the checker ran on every item. Otherwise its status says
what went wrong (load_error, run_error, scorer_error or incomplete) and its numbers are not a result. Every requested task is tried, and
the report is always written, also when the run is interrupted (status "aborted").

Exit status: 0 when every requested task is complete, 2 when one is not (strict, the default) and 1 when the run could not start.
--no-strict exits 0 with incomplete tasks; the report still marks them, and marks the run "experimental". Only a strict run without
--limit in which every task is complete is marked "official" (see the evaluation-result specification in epode-lab/epode, specs/).

Code shipped with a model runs only with --trust-remote-code; for a model id on the Hub that needs --revision COMMIT_HASH as well.

--resume keeps the answers already in DIR and asks again only the items that have none (missing, timed out, lost to the server); the
checkers run on every item again, so a resumed report reads the same as an uninterrupted one. Reports of one or more runs:

    epode-eval report DIR [DIR ...] [--out REPORT.md]     tables of scores, statuses and outcomes (Markdown)
    epode-eval compare DIR_A DIR_B                        per task: difference B - A on the shared items, with a paired 95 % interval
"""
import argparse, hashlib, json, os, re, sys, time, uuid
from . import __version__
from . import scoring as S
from .stats import bootstrap_ci
from .tasks import ALL, REGISTRY

SCHEMA = "epode.eval.result/1"
OUTCOMES = ("correct", "wrong", "refused", "empty", "timeout", "server_error", "scorer_error", "unscored")
FAILED = ("timeout", "server_error", "scorer_error")


def now(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def outcome(text, error, mark, scorer_failed=False, has_calls=False):
    """The one outcome of an item (see the module text)."""
    if error: return error if error in ("timeout", "server_error") else "server_error"
    if scorer_failed: return "scorer_error"
    if mark is None: return "unscored"
    if mark: return "correct"
    if not (text or "").strip() and not has_calls: return "empty"
    return "refused" if S.refusal(text) else "wrong"


def _entry(n, outs, problems, t0, metrics=None, ci=None):
    counts = {k: outs.count(k) for k in OUTCOMES}
    failed = sum(counts[k] for k in FAILED)
    if failed: problems = [f"{counts[k]} of {n} items: {k}" for k in FAILED if counts[k]] + problems
    return dict(status="incomplete" if problems else "complete", n=n, outcomes=counts, metrics=metrics or {}, ci95=ci, problems=problems,
                seconds=round(time.time() - t0, 1))


def _issues(found):
    """Checker problems recorded while scoring, as report lines; per-item scorer errors are already counted as outcomes."""
    return [f"{k}: {v[0]} ({len(v)} items)" for k, v in found.items() if k != "scorer_error"] + \
           [f"scorer_error: {v[0]} ({len(v)} times)" for k, v in found.items() if k == "scorer_error"]


RETRY = ("timeout", "server_error")


def _answer(backend, convs, max_new, tools, prior, reqs):
    """Replies of the backend, reusing prior answers where there are some: prior maps an item's request hash (reqs[i]: its messages,
    tools and token budget) to the sample record of an earlier run of exactly that request. Only items without such a record, or
    whose earlier request failed, are asked again."""
    from .backends import Reply
    if not prior:
        return complete(backend.chat(convs, max_new, tools=tools), len(convs)), 0
    ask, out = [], [None] * len(convs)
    for i, rq in enumerate(reqs):
        p = prior.get(rq)
        if p is None or p.get("outcome") in RETRY:
            ask.append(i)
        else:
            out[i] = Reply(p["reply"], bool(p["stopped"]), p.get("tool_calls"), p.get("n_tokens", 0))
    if ask:
        got = complete(backend.chat([convs[i] for i in ask], max_new, tools=[tools[i] for i in ask] if tools else None), len(ask))
        for i, r in zip(ask, got, strict=True): out[i] = r
    return out, len(convs) - len(ask)


def complete(replies, n):
    """Exactly n replies, in the order asked. A backend that returns fewer than it was asked for has lost some, and which ones cannot be
    known (the second may be missing, not the last): none of its replies is used, all n become server errors, so the task is
    incomplete and a resume asks all of them again. More replies than requests cannot be matched to items and are an error."""
    from .backends import Reply
    replies = list(replies)
    if len(replies) > n:
        raise RuntimeError(f"the backend returned {len(replies)} replies for {n} requests")
    if len(replies) < n:
        why = f"the backend returned {len(replies)} replies for {n} requests; which are missing is unknown, so none is used"
        return [Reply("", False, error="server_error", detail=why) for _ in range(n)]
    return replies


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:32]


def item_keys(t, tools):
    """(key, request) of every item: key = a hash of what the item asks (messages and tools), request = key + the token budget.
    Records carry both, so answers are reused and runs are paired by what was asked, never by position."""
    keys = [_h([it.get("messages", it), (tools[i] if tools else None)]) for i, it in enumerate(t.items)]
    return keys, [_h([k, t.max_new]) for k in keys]


def run_task(t, backend, prior=None):
    """(flat metrics, sample records, report entry) of one loaded task. Raises only if the backend itself raises.
    prior: {request hash: sample record} of an earlier run of this task (resume); a multi-turn task is run again whole."""
    t0 = time.time(); S.take_issues(); name = t.name
    if t.multi_turn:
        res, rec = t.run(backend); rec = list(rec); n = len(t.items); res[f"{name}_n"] = n
        lost = [f"{n - len(rec)} of {n} items have no record"] if len(rec) != n else []
        if len(rec) > n: raise RuntimeError(f"the task returned {len(rec)} records for {n} items")
        outs = [outcome(" ".join(r.get("replies") or []), r.get("error"), None if None in r["ok"] else all(r["ok"]), None in r["ok"]) for r in rec]
        for r, o in zip(rec, outs, strict=True): r["outcome"] = o
        outs += ["server_error"] * (n - len(rec))
        e = _entry(n, outs, lost + _issues(S.take_issues()), t0, dict(res)); res[f"{name}_s"] = e["seconds"]
        keys, reqs = item_keys(t, None)
        return res, [dict(task=name, i=i, key=keys[i], request=reqs[i], **r) for i, r in enumerate(rec)], e
    tools = t.tools() if hasattr(t, "tools") else None
    keys, reqs = item_keys(t, tools)
    out, reused = _answer(backend, [it["messages"] for it in t.items], t.max_new, tools, prior, reqs)
    txt = [r.text for r in out]; n = len(t.items)
    res = {f"{name}_n": n, f"{name}_stop": round(100 * sum(r.stopped for r in out) / n, 2), f"{name}_loop": round(100 * sum(S.loops(x) for x in txt) / n, 2),
           f"{name}_len": round(sum(r.n_tokens for r in out) / n, 1)}
    problems, info = [], {}
    try:
        got = t.score(txt, [r.tool_calls for r in out]) if hasattr(t, "tools") else t.score(txt)      # function-calling tasks get the native calls
        sc, marks = got[0], list(got[1]); info = got[2] if len(got) > 2 else {}
        if len(marks) != n: raise RuntimeError(f"the scorer returned {len(marks)} marks for {n} items")
    except Exception as e:                    # the checker as a whole failed: the replies are kept, nothing is marked
        sc, marks, info = {}, [None] * n, dict(scorer_error=list(range(n))); problems.append(f"scorer failed: {type(e).__name__}: {str(e)[:200]}")
    res.update(sc)
    bad, right = set(info.get("scorer_error") or ()), info.get("correct") or marks
    if len(right) != n: right = [None] * n
    outs = [outcome(r.text, r.error, right[i], i in bad, bool(r.tool_calls)) for i, r in enumerate(out)]
    ci = None
    if marks and any(m is not None for m in marks):
        c = bootstrap_ci([m for m in marks if m is not None]); ci = [c[1], c[2]] if c else None; res[f"{name}_ci95"] = ci
    e = _entry(n, outs, problems + _issues(S.take_issues()), t0, {k: v for k, v in res.items()}, ci); res[f"{name}_s"] = e["seconds"]
    if reused: e["reused"] = reused
    rec = [dict(task=name, i=i, key=keys[i], request=reqs[i], messages=it["messages"], reply=r.text, stopped=r.stopped, n_tokens=r.n_tokens, ok=(None if mk is None else bool(mk)),
                outcome=o, **({"tool_calls": r.tool_calls} if r.tool_calls else {}), **({"error": r.detail or r.error} if r.error else {}), meta=it.get("meta"))
           for i, (it, r, mk, o) in enumerate(zip(t.items, out, marks, outs, strict=True))]
    return res, rec, e


VOLATILE = ("timeout", "retries", "replicas")             # backend settings that do not change the answers


HEX = re.compile(r"^[0-9a-f]{12,64}$")
ID_KEYS = ("checkpoint", "commit", "manifest")             # --fingerprint keys that name the weights themselves


def identity(backend_info):
    """The immutable identity of the weights, or None: the SHA-256 of the weight files (a model folder's manifest, or what an
    epode-inference server reports on /v1/models), a 40-character Hub commit, or a hash passed with --fingerprint checkpoint=,
    commit= or manifest=. A model name, a path or a server address is not an identity: the weights behind it can change."""
    b = backend_info or {}
    ids = {}
    if b.get("weights") and all(isinstance(w, str) and HEX.match(w) for w in b["weights"]):
        ids["weights"] = list(b["weights"])
    if b.get("kind") == "hf" and isinstance(b.get("revision"), str) and re.fullmatch(r"[0-9a-f]{40}", b["revision"]):
        ids["commit"] = b["revision"]
    for k, v in (b.get("fingerprint") or {}).items():
        if k in ID_KEYS and isinstance(v, str) and HEX.match(v.lower()):
            ids[k] = v.lower()
    return ids or None


def fingerprint(backend, backend_info, full):
    """What makes two runs the same run: the model's identity (see identity), its name, the backend settings that change answers
    (sampling, template, revision), the harness version and the item set. --resume reuses answers only within one run."""
    info = {k: v for k, v in (backend_info or {}).items() if k not in VOLATILE}
    return dict(model=getattr(backend, "name", None), identity=identity(backend_info), backend=info, harness=__version__, full=full)


def request_of(t, tools):
    """What the backend is asked for one task: its token budget and a hash of every item's messages and tools."""
    h = hashlib.sha256(json.dumps([[it["messages"] for it in t.items], tools], sort_keys=True, default=str).encode()).hexdigest()
    return dict(max_new=t.max_new, items=len(t.items), sha256=h)


def check_resume(prior_rep, fp, out, have_samples, unverified=False, samples_sha=None):
    """Refuse to resume another run: a different model, backend, sampling, template, harness or item set, or a run that cannot show
    what it was (no report, or a report without a fingerprint). Both runs must also name the same immutable identity of the weights:
    the same model name can serve other weights. unverified=True resumes without one (the report is then never Official)."""
    if not have_samples and prior_rep is None:
        return
    if prior_rep is None:
        raise ValueError(f"--resume: {out} has samples but no scores.json, so the earlier run cannot be identified; run without --resume")
    committed = (prior_rep.get("samples") or {}).get("sha256")
    if have_samples and committed != samples_sha:
        raise ValueError(f"--resume: samples.jsonl in {out} is not the file its scores.json was committed with (another or an unfinished "
                         "run wrote one of them); run without --resume")
    pf = prior_rep.get("fingerprint")
    if pf is None:
        raise ValueError(f"--resume: the run in {out} has no fingerprint (written before epode-eval 0.3), so it cannot be shown to be the "
                         "same run; run without --resume")
    if pf != fp:
        diff = sorted(k for k in set(pf) | set(fp) if pf.get(k) != fp.get(k))
        raise ValueError(f"--resume: the run in {out} is a different run (differs in: {', '.join(diff)}); its answers are not reused")
    if fp.get("identity") is None and not unverified:
        raise ValueError("--resume: the weights have no identity, so this cannot be shown to be the model of the earlier run (the same "
                         "name can serve other weights). Pass --fingerprint checkpoint=<sha256> (both runs), serve a folder with an "
                         "epode_checkpoint.json, or use --resume-unverified (the report is then Experimental)")


def load_prior(out):
    """The committed results of an earlier run in OUT: ({task: [records]}, its report or None, the SHA-256 of samples.jsonl or None)."""
    path = os.path.join(out, "samples.jsonl")
    rp = os.path.join(out, "scores.json")
    rep = json.load(open(rp)) if os.path.exists(rp) else None
    if not os.path.exists(path): return {}, rep, None
    by = {}
    for line in open(path):
        if not line.strip(): continue
        r = json.loads(line); by.setdefault(r["task"], []).append(r)
    return by, rep, _sha_file(path)


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def _write(path, obj):
    """Write a JSON file whole or not at all (a crash in the middle of a write must not leave half a file)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def commit(out, rep, records, order):
    """Make the run's results the results in OUT, in this order: samples.jsonl first (written whole, then renamed), then scores.json,
    which records the SHA-256, count and run id of exactly those samples. A crash between the two leaves a report whose samples hash
    does not match, which --resume refuses; a crash before leaves the earlier pair as it was. progress.json is removed at the end."""
    sp = os.path.join(out, "samples.jsonl"); tmp = sp + ".tmp"; n = 0
    with open(tmp, "w") as f:
        for nm in order:
            for r in records.get(nm) or []:
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
        f.flush(); os.fsync(f.fileno())
    sha = _sha_file(tmp)
    os.replace(tmp, sp)
    rep["samples"] = dict(sha256=sha, records=n, run_id=rep["run_id"])
    _write(os.path.join(out, "scores.json"), rep)
    pg = os.path.join(out, "progress.json")
    if os.path.exists(pg): os.remove(pg)


def evaluate(backend, names, out, limit=0, full=False, strict=True, registry=None, backend_info=None, resume=False, resume_unverified=False):
    """Run the named tasks and return the report (OUT/progress.json after every task; OUT/scores.json with OUT/samples.jsonl at the end).
    resume: keep the answers of an earlier run in OUT and ask only the items it has no answer for (missing, timed out, lost to the
    server); its checker runs again on every item. A task the earlier run completed is not asked again at all. While the run goes, the
    report is in OUT/progress.json; scores.json and samples.jsonl are committed together at the end or when interrupted. Resuming is refused
    unless the earlier run has the same fingerprint (model, backend settings, harness, item set); the resumed run covers every task
    of the earlier one, so no earlier sample is dropped."""
    registry = REGISTRY if registry is None else registry
    os.makedirs(out, exist_ok=True); path = os.path.join(out, "scores.json")
    prior_raw, prior_rep, samples_sha = load_prior(out) if resume else ({}, None, None)
    fp = fingerprint(backend, backend_info, full)
    if resume:
        check_resume(prior_rep, fp, out, bool(prior_raw), unverified=resume_unverified, samples_sha=samples_sha)
    if resume and prior_rep and (prior_rep.get("args") or {}).get("limit", limit) != limit:
        raise ValueError(f"--resume with --limit {limit}, but the run in {out} used --limit {prior_rep['args']['limit']}")
    if resume and prior_rep:                  # the resumed run covers every task of the earlier one, so none of its samples is dropped
        names = list(dict.fromkeys(list((prior_rep.get("args") or {}).get("tasks") or []) + list(names)))
    names = [x for x in names if x]
    if not names:
        raise ValueError("no task to run (the task list is empty)")
    prior = {t: {r["request"]: r for r in rs if r.get("request")} for t, rs in prior_raw.items()}     # reuse by request, never by position
    run_id = uuid.uuid4().hex
    rep = dict(schema=SCHEMA, harness=dict(name="epode-eval", version=__version__), model=getattr(backend, "name", None), backend=backend_info or {},
               fingerprint=fp, run_id=run_id, samples=None,
               created=now(), finished=None, args=dict(tasks=list(names), limit=limit, full=full, strict=strict, resumed=bool(prior),
                                                   **({"resume_unverified": True} if resume and resume_unverified and prior else {})), status="running",
               result_class="experimental", incomplete=[], outcomes={}, tasks={}, limit=limit, full=full)
    records = {}                              # task -> its sample records of this run (or the earlier ones it keeps)
    progress = os.path.join(out, "progress.json")     # the report as the run goes; scores.json changes only when the results are committed
    try:
        for nm in names:
            t0 = time.time()
            try:
                if nm not in registry: raise KeyError(f"unknown task (known: {', '.join(registry)})")
                t = registry[nm](n=None, full=full)
                if limit: t.items = t.items[:limit]
                if not t.items: raise ValueError("the task has no items")
            except Exception as e:
                print(f"{nm}: not loaded ({type(e).__name__}: {str(e)[:160]})", flush=True); rep[f"{nm}_error"] = repr(e)[:300]
                records[nm] = list(prior_raw.get(nm) or [])      # keep the earlier answers of a task that could not be loaded this time
                rep["tasks"][nm] = dict(status="load_error", n=0, outcomes={}, metrics={}, ci95=None, problems=[f"{type(e).__name__}: {str(e)[:300]}"],
                                        seconds=round(time.time() - t0, 1))
            else:
                req = request_of(t, t.tools() if hasattr(t, "tools") else None)
                pr = prior.get(nm) if not t.multi_turn else None       # matched item by item on the request hash
                try:
                    res, rec, entry = run_task(t, backend, pr)
                except Exception as e:
                    print(f"{nm}: failed ({type(e).__name__}: {str(e)[:160]})", flush=True); rep[f"{nm}_error"] = repr(e)[:300]
                    rep["tasks"][nm] = dict(status="run_error", n=len(t.items), outcomes={}, metrics={}, ci95=None,
                                            problems=[f"{type(e).__name__}: {str(e)[:300]}"], seconds=round(time.time() - t0, 1), request=req)
                    records[nm] = list(prior_raw.get(nm) or [])  # keep the earlier answers of a task that failed this time
                else:
                    entry["request"] = req
                    rep.update(res); rep["tasks"][nm] = entry
                    records[nm] = [dict(r, run_id=run_id) for r in rec]
                    print(nm, json.dumps({k: v for k, v in res.items() if not k.endswith(("_turns",))}), flush=True)
                    if entry["status"] != "complete": print(f"{nm}: NOT COMPLETE: " + "; ".join(entry["problems"]), flush=True)
            rep[f"{nm}_status"] = rep["tasks"][nm]["status"]
            _write(progress, rep)
        rep["status"] = "done"
    except BaseException as e:               # interrupted or an error outside the tasks: say so in the report, then pass it on
        rep["status"] = "aborted"; rep["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        raise
    finally:
        done = rep["tasks"]
        rep["incomplete"] = [nm for nm in names if done.get(nm, {}).get("status") != "complete"]
        for nm in names: done.setdefault(nm, dict(status="not_run", n=0, outcomes={}, metrics={}, ci95=None, problems=["the run ended before this task"], seconds=0))
        rep["outcomes"] = {k: sum(d["outcomes"].get(k, 0) for d in done.values()) for k in OUTCOMES}
        if rep["status"] == "done": rep["status"] = "incomplete" if rep["incomplete"] else "complete"
        official_tasks = all(getattr(registry.get(nm), "official", True) for nm in names)      # a task may say it is not a benchmark
        named = fp["identity"] is not None and not rep["args"].get("resume_unverified")     # Official needs a named checkpoint
        rep["result_class"] = "official" if rep["status"] == "complete" and strict and not limit and official_tasks and named else "experimental"
        if rep["status"] == "complete" and not named:
            rep["result_class_note"] = "experimental: the weights have no identity (a SHA-256 of the weights or a Hub commit)"
        for nm in names:                                   # not reached (interrupted): its earlier answers stay
            if nm not in records and prior_raw.get(nm): records[nm] = list(prior_raw[nm])
        rep["finished"] = now(); commit(out, rep, records, names)
    return rep


def exit_code(report, strict=True):
    return 2 if strict and report["status"] != "complete" else 0


def _sha(text_or_file):
    if not text_or_file: return None
    data = open(text_or_file, "rb").read() if os.path.isfile(text_or_file) else str(text_or_file).encode()
    return hashlib.sha256(data).hexdigest()


def _weights(model_dir):
    """SHA-256 of a local model folder's weight files: from its epode_checkpoint.json if it has one (cheap: they are written there),
    else computed from its *.safetensors files (reads every byte once). None for a Hub id (use --revision with a commit hash)."""
    if not os.path.isdir(model_dir): return None
    p = os.path.join(model_dir, "epode_checkpoint.json")
    if os.path.isfile(p):
        return [w.get("sha256") for w in json.load(open(p)).get("weights", [])]
    files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    out = []
    for f in files:
        h = hashlib.sha256()
        with open(os.path.join(model_dir, f), "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
        out.append(h.hexdigest())
    return out or None


def main(argv=None):
    """Parse the command line, run, and return the report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--hf"); g.add_argument("--openai")
    ap.add_argument("--model", default=None, help="model name on the OpenAI-compatible server"); ap.add_argument("--tasks", default="all")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--full", action="store_true")
    ap.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True, help="exit with status 2 unless every task is complete (default)")
    ap.add_argument("--trust-remote-code", action="store_true", help="run the code shipped with the model (HF backend); a Hub id also needs --revision")
    ap.add_argument("--revision", default=None, help="commit hash of the Hub model repository (required with --trust-remote-code for a Hub id)")
    ap.add_argument("--chat-template", default=None, help="file or string that replaces the tokenizer's chat template (HF backend)")
    ap.add_argument("--budget-tokens", type=int, default=64000); ap.add_argument("--concurrency", type=int, default=32, help="requests in flight per server")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds before one request counts as timed out (server backend)")
    ap.add_argument("--retries", type=int, default=4, help="extra attempts after a failed request (server backend)")
    ap.add_argument("--extra", default=None, help='JSON merged into every request, e.g. \'{"stop_token_ids": [9, 0, 4]}\' for a vLLM server')
    ap.add_argument("--resume", action="store_true", help="keep the answers already in OUT and ask only the missing, timed-out and lost items")
    ap.add_argument("--resume-unverified", action="store_true", help="resume although the weights have no identity (the report is then Experimental)")
    ap.add_argument("--fingerprint", action="append", default=[], metavar="KEY=VALUE",
                    help="what else identifies the model (e.g. checkpoint=<sha256>); part of the run's fingerprint, which --resume must match")
    ap.add_argument("--qa", default=None, metavar="FILE", help='add the task "qa": your own questions, a JSONL file of {"question", "answer"} rows '
                    "(correct when the reply contains the answer)")
    a = ap.parse_args(argv)
    from .backends import HFBackend, OpenAIBackend
    if a.hf:
        be = HFBackend(a.hf, budget_tokens=a.budget_tokens, chat_template=a.chat_template, trust_remote_code=a.trust_remote_code, revision=a.revision)
        info = dict(kind="hf", revision=a.revision, trust_remote_code=a.trust_remote_code, chat_template=_sha(a.chat_template),
                    weights=_weights(a.hf))
    else:
        extra = json.loads(a.extra) if a.extra else None
        be = OpenAIBackend(a.openai, a.model, concurrency=a.concurrency, timeout=a.timeout, retries=a.retries, extra=extra)
        info = dict(kind="openai", replicas=len(be.urls), extra=extra, timeout=a.timeout, retries=a.retries)      # the address is not recorded
        served = be.served_weights()             # an epode-inference server reports the hashes of the weights it serves
        if served: info["weights"] = served
    bad = [x for x in a.fingerprint if "=" not in x]
    if bad: ap.error(f"--fingerprint takes KEY=VALUE, not {bad[0]!r}")
    if a.fingerprint: info["fingerprint"] = dict(x.split("=", 1) for x in a.fingerprint)
    names = ALL if a.tasks == "all" else [x for x in a.tasks.split(",") if x]
    registry = REGISTRY
    if a.qa:
        from .tasks import qa_task
        registry = dict(REGISTRY, qa=qa_task(a.qa))
    return evaluate(be, names, a.out, limit=a.limit, full=a.full, strict=a.strict, registry=registry, backend_info=info, resume=a.resume,
                    resume_unverified=a.resume_unverified)


def cli(argv=None):
    """Entry point of `python -m epode_eval.run` and `epode-eval`: the exit status says whether the run is complete.
    `epode-eval report ...` and `epode-eval compare ...` go to epode_eval.report."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("report", "compare"):
        from .report import main as report_main
        return report_main(argv)
    try:
        rep = main(argv)
    except KeyboardInterrupt:
        print("interrupted; the report so far is in scores.json (status: aborted)", file=sys.stderr); return 130
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr); return 1
    code = exit_code(rep, rep["args"]["strict"])
    bad = ", ".join(f"{nm} ({rep['tasks'][nm]['status']})" for nm in rep["incomplete"])
    print(f"status: {rep['status']} ({rep['result_class']})" + (f"; not complete: {bad}" if bad else ""), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(cli())
