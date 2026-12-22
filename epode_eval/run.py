"""Command line:  python -m epode_eval.run (--hf PATH | --openai URL --model NAME) --tasks a,b,c|all --out DIR [--limit N] [--full]

Writes DIR/scores.json (every metric, sample sizes, seconds) and DIR/samples.jsonl (every prompt, reply and mark), and prints one line per
task. --limit N caps each task at N items (quick checks); --full uses the full test sets where the default is a seeded sample."""
import argparse, json, os, sys, time
from . import scoring as S
from .stats import bootstrap_ci
from .tasks import ALL, REGISTRY


def run_task(t, backend):
    t0 = time.time()
    if t.multi_turn:
        res, rec = t.run(backend); res[f"{t.name}_n"] = len(t.items); res[f"{t.name}_s"] = round(time.time() - t0, 1)
        return res, [dict(task=t.name, i=i, **r) for i, r in enumerate(rec)]
    tools = t.tools() if hasattr(t, "tools") else None
    out = backend.chat([it["messages"] for it in t.items], t.max_new, tools=tools)
    txt = [r.text for r in out]; n = len(out)
    res = {f"{t.name}_n": n, f"{t.name}_stop": round(100 * sum(r.stopped for r in out) / n, 2), f"{t.name}_loop": round(100 * sum(S.loops(x) for x in txt) / n, 2),
           f"{t.name}_len": round(sum(r.n_tokens for r in out) / n, 1)}
    sc, marks = t.score(txt, [r.tool_calls for r in out]) if t.name == "bfcl" else t.score(txt)
    res.update(sc)
    if marks and any(m is not None for m in marks):
        ci = bootstrap_ci([m for m in marks if m is not None]); res[f"{t.name}_ci95"] = [ci[1], ci[2]] if ci else None
    res[f"{t.name}_s"] = round(time.time() - t0, 1)
    rec = [dict(task=t.name, i=i, messages=it["messages"], reply=r.text, stopped=r.stopped, ok=(None if mk is None else bool(mk)), meta=it.get("meta"))
           for i, (it, r, mk) in enumerate(zip(t.items, out, marks))]
    return res, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--hf"); g.add_argument("--openai")
    ap.add_argument("--model", default=None, help="model name on the OpenAI-compatible server"); ap.add_argument("--tasks", default="all")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--full", action="store_true")
    ap.add_argument("--chat-template", default=None, help="file or string that replaces the tokenizer's chat template (HF backend)")
    ap.add_argument("--budget-tokens", type=int, default=64000); ap.add_argument("--concurrency", type=int, default=32, help="requests in flight per server")
    ap.add_argument("--extra", default=None, help='JSON merged into every request, e.g. \'{"stop_token_ids": [9, 0, 4]}\' for a vLLM server')
    a = ap.parse_args(argv)
    from .backends import HFBackend, OpenAIBackend
    be = HFBackend(a.hf, budget_tokens=a.budget_tokens, chat_template=a.chat_template) if a.hf else OpenAIBackend(a.openai, a.model, concurrency=a.concurrency, extra=json.loads(a.extra) if a.extra else None)
    names = ALL if a.tasks == "all" else a.tasks.split(",")
    os.makedirs(a.out, exist_ok=True); scores = dict(model=be.name, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), limit=a.limit, full=a.full)
    with open(os.path.join(a.out, "samples.jsonl"), "w") as f:
        for nm in names:
            try:
                t = REGISTRY[nm](n=None, full=a.full)
                if a.limit: t.items = t.items[:a.limit]
            except Exception as e:
                print(f"{nm}: not loaded ({type(e).__name__}: {str(e)[:160]})", flush=True); scores[f"{nm}_error"] = repr(e)[:300]; continue
            res, rec = run_task(t, be); scores.update(res)
            for r in rec: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(nm, json.dumps({k: v for k, v in res.items() if not k.endswith(("_turns",))}), flush=True)
            json.dump(scores, open(os.path.join(a.out, "scores.json"), "w"), indent=1, ensure_ascii=False)
    return scores


if __name__ == "__main__":
    main()
