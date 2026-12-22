#!/usr/bin/env python3
"""run_hf.py --hf MODEL --benches ruler,niah --lengths 4k,8k,16k,32k --out DIR [--n 25] [--max-len N]

Long-context benchmarks for any Hugging Face causal LM. Requests are built with the model's OWN tokenizer (lengths are counted in its
tokens, as RULER does), rendered with the model's chat template (--mode chat, default) or as plain text (--mode base), the answer prefix
is appended after the generation prompt, and the reply is generated greedily. Scoring and aggregation are those of longx_run.py.
Benchmark data: run longx_fetch_data.py first (LONGX_EVALDATA, default ./evaldata). Results: DIR/<bench>_<len>.json + DIR/preds/.
"""
import argparse, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("LONGX_ROOT", str(Path.cwd() / "longctx_work")); os.environ.setdefault("LONGX_EVALDATA", str(Path.cwd() / "evaldata"))
import longx_common as C
import longx_run as R


class HFTok:
    """The tokenizer interface the request builders use, over a Hugging Face tokenizer."""
    def __init__(self, tok):
        self.tok = tok; self.nl = self.enc("\n")
    def enc(self, t): return self.tok.encode(t, add_special_tokens=False) if t else []
    def enc_batch(self, texts): return [self.enc(t) for t in texts]
    def count(self, t): return len(self.enc(t))
    def counts(self, texts): return [len(x) for x in self.enc_batch(texts)]
    def dec_plain(self, ids): return self.tok.decode(ids, skip_special_tokens=False)
    def decode(self, ids): return self.tok.decode(ids, skip_special_tokens=True)


class HFPrompter:
    """Chat mode: the model's chat template with the generation prompt, then the answer prefix. Base mode: plain text + prefix."""
    def __init__(self, tok, mode): self.tok, self.mode = tok, mode
    def render(self, r):
        pre = r.get("answer_prefix") or ""
        if self.mode == "base" or r.get("raw"):
            pre = r.get("answer_prefix_base", pre) or ""
            bos = [self.tok.tok.bos_token_id] if self.tok.tok.bos_token_id is not None else []
            return bos + self.tok.enc((r.get("system", "") + "\n\n" if r.get("system") else "") + (r.get("user") or "") + pre)
        msgs = r.get("messages") or (([{"role": "system", "content": r["system"]}] if r.get("system") else []) + [{"role": "user", "content": r["user"]}])
        ids = self.tok.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"): ids = ids["input_ids"]
        return list(ids) + (self.tok.enc(pre.lstrip()) if pre.strip() else [])
    def overhead(self, answer_prefix="", system=None):
        return len(self.render({"user": "", "answer_prefix": answer_prefix, "system": system})) + 2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--hf", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--benches", default="ruler,niah"); ap.add_argument("--lengths", default="4k,8k,16k,32k"); ap.add_argument("--mode", default="chat", choices=["chat", "base"])
    ap.add_argument("--n", type=int, default=25); ap.add_argument("--niah-reps", type=int, default=2); ap.add_argument("--n-nolima", type=int, default=64); ap.add_argument("--n-lbv2", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--budget-tokens", type=int, default=140000)
    a = ap.parse_args()
    from epode_eval.backends import HFBackend
    be = HFBackend(a.hf, budget_tokens=a.budget_tokens, max_batch=16)
    tok = HFTok(be.tok); prompter = HFPrompter(tok, a.mode)
    C.Prompter = lambda t, mode: HFPrompter(tok, mode)                      # the builders size requests with this renderer
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(n=a.n, n_at={}, niah_reps=a.niah_reps, n_nolima=a.n_nolima, n_lbv2=a.n_lbv2, seed=a.seed, rebuild=False, ruler_tasks=None)
    C.REQS = out / "requests"
    import longx_haystack
    longx_haystack.PREP = out / "prep"                                     # haystack token counts are cached per tokenizer
    for lname, L in C.parse_lengths(a.lengths):
        for bench in a.benches.split(","):
            reqs, _ = R.build_requests(tok, bench, L, ns, print)
            P, M, cuts = [], [], 0
            for r in reqs:
                ids, mn, cut = C.fit_prompt(tok, prompter, r, L); P.append(ids); M.append(mn); cuts += cut > 0
            t0 = time.time(); gens = be.generate_ids(P, max(M)); dt = time.time() - t0
            preds = [tok.decode(g[:m]) for (g, _), m in zip(gens, M)]
            scores = [R.score(bench, r, p) for r, p in zip(reqs, preds)]; metrics = R.aggregate(bench, reqs, scores, preds)
            json.dump(dict(model=a.hf, bench=bench, length=L, n=len(reqs), mode=a.mode, metrics=metrics, gen_seconds=round(dt, 1), runtime_middle_cuts=cuts),
                      open(out / f"{bench}_{lname}.json", "w"), indent=1)
            with open(out / "preds" / f"{bench}_{lname}.jsonl", "w") as f:
                for r, p, s in zip(reqs, preds, scores): f.write(json.dumps(dict(id=r["id"], task=r.get("task"), score=s, pred=p), ensure_ascii=False) + "\n")
            print(f"{bench} {lname}: n={len(reqs)} score={metrics.get('score')} ({dt:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
