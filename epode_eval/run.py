"""Command line:  python -m epode_eval.run (--hf PATH | --openai URL --model NAME) --tasks a,b,c|all --out DIR [--limit N] [--full]

Writes DIR/scores.json (the report: every metric, sample sizes, seconds, and what happened to every item) and DIR/samples.jsonl (every
prompt, reply, mark and outcome), and prints one line per task. --limit N caps each task at N items (quick checks); --full uses the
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
import argparse, json, os, sys, time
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


def _answer(backend, convs, max_new, tools, prior):
    """Replies of the backend, reusing prior answers where there are some: prior[i] is a sample record of an earlier run of the same
    item, or None. Only items without a prior record or whose earlier request failed are asked again."""
    from .backends import Reply
    if not prior:
        return backend.chat(convs, max_new, tools=tools), 0
    ask = [i for i in range(len(convs)) if prior[i] is None or prior[i].get("outcome") in RETRY]
    out = [None if i in set(ask) else Reply(prior[i]["reply"], bool(prior[i]["stopped"]), prior[i].get("tool_calls"), prior[i].get("n_tokens", 0))
           for i in range(len(convs))]
    if ask:
        got = backend.chat([convs[i] for i in ask], max_new, tools=[tools[i] for i in ask] if tools else None)
        for i, r in zip(ask, got): out[i] = r
    return out, len(convs) - len(ask)


def run_task(t, backend, prior=None):
    """(flat metrics, sample records, report entry) of one loaded task. Raises only if the backend itself raises.
    prior: sample records of an earlier run of this task, by item index (resume); a multi-turn task is run again whole."""
    t0 = time.time(); S.take_issues(); name = t.name
    if t.multi_turn:
        res, rec = t.run(backend); n = len(rec); res[f"{name}_n"] = len(t.items)
        outs = [outcome(" ".join(r.get("replies") or []), r.get("error"), None if None in r["ok"] else all(r["ok"]), None in r["ok"]) for r in rec]
        for r, o in zip(rec, outs): r["outcome"] = o
        e = _entry(n, outs, _issues(S.take_issues()), t0, dict(res)); res[f"{name}_s"] = e["seconds"]
        return res, [dict(task=name, i=i, **r) for i, r in enumerate(rec)], e
    tools = t.tools() if hasattr(t, "tools") else None
    if prior is not None and (len(prior) != len(t.items) or any(p is not None and p.get("messages") != it["messages"] for p, it in zip(prior, t.items))):
        prior = None                         # the items changed since the earlier run (other --limit, --full or data): ask everything
    out, reused = _answer(backend, [it["messages"] for it in t.items], t.max_new, tools, prior)
    txt = [r.text for r in out]; n = len(out)
    res = {f"{name}_n": n, f"{name}_stop": round(100 * sum(r.stopped for r in out) / n, 2), f"{name}_loop": round(100 * sum(S.loops(x) for x in txt) / n, 2),
           f"{name}_len": round(sum(r.n_tokens for r in out) / n, 1)}
    problems, info = [], {}
    try:
        got = t.score(txt, [r.tool_calls for r in out]) if hasattr(t, "tools") else t.score(txt)      # function-calling tasks get the native calls
        sc, marks = got[0], list(got[1]); info = got[2] if len(got) > 2 else {}
    except Exception as e:                    # the checker as a whole failed: the replies are kept, nothing is marked
        sc, marks, info = {}, [None] * n, dict(scorer_error=list(range(n))); problems.append(f"scorer failed: {type(e).__name__}: {str(e)[:200]}")
    res.update(sc)
    bad, right = set(info.get("scorer_error") or ()), info.get("correct") or marks
    outs = [outcome(r.text, r.error, right[i], i in bad, bool(r.tool_calls)) for i, r in enumerate(out)]
    ci = None
    if marks and any(m is not None for m in marks):
        c = bootstrap_ci([m for m in marks if m is not None]); ci = [c[1], c[2]] if c else None; res[f"{name}_ci95"] = ci
    e = _entry(n, outs, problems + _issues(S.take_issues()), t0, {k: v for k, v in res.items()}, ci); res[f"{name}_s"] = e["seconds"]
    if reused: e["reused"] = reused
    rec = [dict(task=name, i=i, messages=it["messages"], reply=r.text, stopped=r.stopped, n_tokens=r.n_tokens, ok=(None if mk is None else bool(mk)),
                outcome=o, **({"tool_calls": r.tool_calls} if r.tool_calls else {}), **({"error": r.detail or r.error} if r.error else {}), meta=it.get("meta"))
           for i, (it, r, mk, o) in enumerate(zip(t.items, out, marks, outs))]
    return res, rec, e


def load_prior(out):
    """Sample records of an earlier run in OUT, as {task: [record or None by item index]}, and its report (or None)."""
    path = os.path.join(out, "samples.jsonl")
    if not os.path.exists(path): return {}, None
    by = {}
    for line in open(path):
        if not line.strip(): continue
        r = json.loads(line); by.setdefault(r["task"], {})[r["i"]] = r
    prior = {t: [d.get(i) for i in range(max(d) + 1)] for t, d in by.items()}
    rp = os.path.join(out, "scores.json")
    return prior, (json.load(open(rp)) if os.path.exists(rp) else None)


def _write(path, obj):
    """Write the report whole or not at all (a crash in the middle of a write must not leave half a file)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def evaluate(backend, names, out, limit=0, full=False, strict=True, registry=None, backend_info=None, resume=False):
    """Run the named tasks and return the report (also written to OUT/scores.json after every task and at the end).
    resume: keep the answers of an earlier run in OUT and ask only the items it has no answer for (missing, timed out, lost to the
    server); its checker runs again on every item. A task the earlier run completed is not asked again at all."""
    registry = REGISTRY if registry is None else registry
    os.makedirs(out, exist_ok=True); path = os.path.join(out, "scores.json")
    prior, prior_rep = load_prior(out) if resume else ({}, None)
    if resume and prior_rep and (prior_rep.get("args") or {}).get("limit", limit) != limit:
        raise ValueError(f"--resume with --limit {limit}, but the run in {out} used --limit {prior_rep['args']['limit']}")
    rep = dict(schema=SCHEMA, harness=dict(name="epode-eval", version=__version__), model=getattr(backend, "name", None), backend=backend_info or {},
               created=now(), finished=None, args=dict(tasks=list(names), limit=limit, full=full, strict=strict, resumed=bool(prior)), status="running",
               result_class="experimental", incomplete=[], outcomes={}, tasks={}, limit=limit, full=full)
    tmp_samples = os.path.join(out, "samples.jsonl.tmp")      # written as the run goes, put in place at the end (resume reads the old file)
    try:
        with open(tmp_samples, "w") as f:
            for nm in names:
                t0 = time.time()
                try:
                    if nm not in registry: raise KeyError(f"unknown task (known: {', '.join(registry)})")
                    t = registry[nm](n=None, full=full)
                    if limit: t.items = t.items[:limit]
                    if not t.items: raise ValueError("the task has no items")
                except Exception as e:
                    print(f"{nm}: not loaded ({type(e).__name__}: {str(e)[:160]})", flush=True); rep[f"{nm}_error"] = repr(e)[:300]
                    rep["tasks"][nm] = dict(status="load_error", n=0, outcomes={}, metrics={}, ci95=None, problems=[f"{type(e).__name__}: {str(e)[:300]}"],
                                            seconds=round(time.time() - t0, 1))
                else:
                    try:
                        res, rec, entry = run_task(t, backend, prior.get(nm) if not t.multi_turn else None)
                    except Exception as e:
                        print(f"{nm}: failed ({type(e).__name__}: {str(e)[:160]})", flush=True); rep[f"{nm}_error"] = repr(e)[:300]
                        rep["tasks"][nm] = dict(status="run_error", n=len(t.items), outcomes={}, metrics={}, ci95=None,
                                                problems=[f"{type(e).__name__}: {str(e)[:300]}"], seconds=round(time.time() - t0, 1))
                    else:
                        rep.update(res); rep["tasks"][nm] = entry
                        for r in rec: f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                        print(nm, json.dumps({k: v for k, v in res.items() if not k.endswith(("_turns",))}), flush=True)
                        if entry["status"] != "complete": print(f"{nm}: NOT COMPLETE: " + "; ".join(entry["problems"]), flush=True)
                rep[f"{nm}_status"] = rep["tasks"][nm]["status"]
                _write(path, rep)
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
        rep["result_class"] = "official" if rep["status"] == "complete" and strict and not limit else "experimental"
        rep["finished"] = now(); _write(path, rep)
        if os.path.exists(tmp_samples): os.replace(tmp_samples, os.path.join(out, "samples.jsonl"))
    return rep


def exit_code(report, strict=True):
    return 2 if strict and report["status"] != "complete" else 0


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
    a = ap.parse_args(argv)
    from .backends import HFBackend, OpenAIBackend
    if a.hf:
        be = HFBackend(a.hf, budget_tokens=a.budget_tokens, chat_template=a.chat_template, trust_remote_code=a.trust_remote_code, revision=a.revision)
        info = dict(kind="hf", revision=a.revision, trust_remote_code=a.trust_remote_code)
    else:
        extra = json.loads(a.extra) if a.extra else None
        be = OpenAIBackend(a.openai, a.model, concurrency=a.concurrency, timeout=a.timeout, retries=a.retries, extra=extra)
        info = dict(kind="openai", replicas=len(be.urls), extra=extra, timeout=a.timeout, retries=a.retries)      # the address is not recorded
    names = ALL if a.tasks == "all" else [x for x in a.tasks.split(",") if x]
    return evaluate(be, names, a.out, limit=a.limit, full=a.full, strict=a.strict, backend_info=info, resume=a.resume)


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
