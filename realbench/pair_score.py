#!/usr/bin/env python3
"""pair_score.py (--hf MODEL | --epode CKPT) --items DIR --out PREFIX [--trust-remote-code] [--bos auto|none|ID] [--limit N]
[--budget TOKENS] [--types lang.entity,...]  (--limit = items per domain and type)   (RealBench v1, 2026-12-22)

For every minimal-pair item: the log-probability (natural log, whole string, the model's own tokenizer) of
  prefix + good, prefix + bad          -> d  = lp(good) - lp(bad); the item is passed when d > 0
  good, bad without the prefix (blind) -> db = the same without context; a pair a model separates blind is a surface artefact
Shared tokens before the change cancel in d, so d only measures the change and what follows it. Every string starts with the
model's start token (--bos none: no start token; the first token then is not scored, the same for both strings).
Outputs: PREFIX.items.jsonl.gz (id, domain, type, d, db, bytes of the two continuations) and PREFIX.json (per type and per domain:
n, accuracy, blind accuracy, context-only accuracy on items the blind pass does not separate by more than 1 nat, mean d per byte)."""
import argparse, glob, gzip, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_io import load_hf, load_epode       # model loading and start-token handling (the same as the held-out BPB scorer)


def seq_logprobs(fwd, seqs, budget):
    """Total log-probability of each token sequence (positions 1..n-1 scored given the previous ones)."""
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i])); out = [0.0] * len(seqs); i = 0
    while i < len(order):
        L = len(seqs[order[i]]); b = max(1, budget // L); idx = order[i:i + b]; i += b
        x = torch.zeros(len(idx), L, dtype=torch.long)
        for r, j in enumerate(idx): x[r, :len(seqs[j])] = torch.tensor(seqs[j])
        x = x.cuda()
        with torch.no_grad():
            lg = fwd(x)
            for r, j in enumerate(idx):
                n = len(seqs[j])
                if n < 2: continue
                lp = torch.log_softmax(lg[r, :n - 1].float(), -1).gather(1, x[r, 1:n, None])
                out[j] = float(lp.sum())
        del lg
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--hf"); g.add_argument("--epode")
    ap.add_argument("--items", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--trust-remote-code", action="store_true"); ap.add_argument("--bos", default="auto")
    ap.add_argument("--budget", type=int, default=12288); ap.add_argument("--types", default="")
    ap.add_argument("--domains", default=""); ap.add_argument("--maxlen", type=int, default=0)  # maxlen: short-context models (GPT-2: 1024)
    a = ap.parse_args()
    fwd, enc, start, info = load_hf(a.hf, a.trust_remote_code, a.bos) if a.hf else load_epode(a.epode)
    types = set(a.types.split(",")) if a.types else None
    items = []
    import random
    for f in sorted(glob.glob(os.path.join(a.items, "*.jsonl"))):
        by = {}
        for l in open(f):
            it = json.loads(l)
            if types and it["type"] not in types: continue
            if a.domains and it["domain"] not in a.domains.split(","): continue
            by.setdefault(it["type"], []).append(it)
        for t, lst in sorted(by.items()):                                        # --limit: a seeded random sample per domain and type
            if a.limit: random.Random(f"{f}:{t}").shuffle(lst); lst = lst[:a.limit]
            items += lst
    t0 = time.time()
    def ids(s):
        x = enc(s)[0]; return ([start] if start is not None else []) + list(x)
    def fit(x, y):                                                              # drop the same leading prefix tokens from both strings
        k = max(len(x), len(y)) - a.maxlen
        if a.maxlen <= 0 or k <= 0: return x, y
        h = 1 if start is not None else 0; return x[:h] + x[h + k:], y[:h] + y[h + k:]
    seqs = []
    for it in items:
        g, b = fit(ids(it["prefix"] + it["good"]), ids(it["prefix"] + it["bad"])); gb, bb = fit(ids(it["good"]), ids(it["bad"]))
        seqs += [g, b, gb, bb]
    ntok = sum(len(s) for s in seqs); print(f"{len(items)} items, {ntok} tokens", flush=True)
    lp = []
    for k in range(0, len(seqs), 40000):                                         # progress in chunks
        lp += seq_logprobs(fwd, seqs[k:k + 40000], a.budget)
        print(f"{min(k + 40000, len(seqs))}/{len(seqs)} sequences {time.time() - t0:.0f}s", flush=True)
    res = []
    with gzip.open(a.out + ".items.jsonl.gz", "wt") as w:
        for i, it in enumerate(items):
            d, db = lp[4 * i] - lp[4 * i + 1], lp[4 * i + 2] - lp[4 * i + 3]
            r = dict(id=it["id"], domain=it["domain"], type=it["type"], d=round(d, 4), db=round(db, 4),
                     nb_good=len(it["good"].encode()), nb_bad=len(it["bad"].encode()))
            res.append(r); w.write(json.dumps(r) + "\n")
    def summ(rs):
        if not rs: return {}
        n = len(rs); cx = [r for r in rs if abs(r["db"]) <= 1.0]
        return dict(n=n, acc=round(100 * sum(r["d"] > 0 for r in rs) / n, 2), blind_acc=round(100 * sum(r["db"] > 0 for r in rs) / n, 2),
                    ctx_n=len(cx), ctx_acc=round(100 * sum(r["d"] > 0 for r in cx) / max(1, len(cx)), 2),
                    gain=round(sum(r["d"] - r["db"] for r in rs) / n, 4),
                    xent=round(sum(math.log1p(math.exp(-r["d"])) if r["d"] > -30 else -r["d"] for r in rs) / n / math.log(2), 4), d_per_kb=round(1000 * sum(r["d"] / max(1, r["nb_good"]) for r in rs) / n, 3))
    by_t, by_d = {}, {}
    for r in res: by_t.setdefault(r["type"], []).append(r); by_d.setdefault(r["domain"], []).append(r)
    out = dict(info=info, items=len(res), tokens=ntok, seconds=round(time.time() - t0), all=summ(res),
               by_type={t: summ(v) for t, v in sorted(by_t.items())}, by_domain={d: summ(v) for d, v in sorted(by_d.items())})
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    print("PAIRS", json.dumps(dict(all=out["all"], by_type={t: (v["acc"], v["blind_acc"], v["ctx_acc"]) for t, v in out["by_type"].items()})), flush=True)


if __name__ == "__main__":
    main()
