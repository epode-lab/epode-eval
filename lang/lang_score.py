#!/usr/bin/env python3
"""lang_score.py --hf MODEL | --epode CKPT --data DIR --out PREFIX [--bos auto|none|ID] [--limit N] (2026-12-22): score lang_v1.
For every option: log-probability of the option text right after the context (tokens after the common prefix of tokenize(context) and
tokenize(context + option), so the same characters are scored for every tokenizer), and the same after a short task cue alone (blind).
Three choices per item: raw (highest total log-probability), per_byte (highest log-probability per UTF-8 byte), pmi (highest total
log-probability minus blind log-probability: how much the context raises the option). The headline of a task is fixed before any model is
compared: raw for sent_order and consistency (options are nearly or exactly the same characters), pmi for next_para, qa_match and
title_match (options are different texts with different prior probabilities). Context is cut from the left so that one window of 4,000
tokens holds context + option. Output PREFIX.json (per task and language: accuracy for the three choices, headline) and PREFIX.items.jsonl."""
import argparse, glob, json, os, sys, time, math, collections
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fresh_text"))   # model loaders of fresh_text/world_score.py
from world_score import load_hf, load_epode
HEAD = dict(sent_order="raw", consistency="raw", next_para="pmi", qa_match="pmi", title_match="pmi")
CUE = dict(next_para="\n\n", sent_order="\n\n", consistency="\n\n", qa_match="Answer:\n", title_match="Title:")
MAXT = 4000
def plan(enc, start, ctx, opt):
    a = enc(ctx)[0]; b = enc(ctx + opt)[0]; c = 0
    while c < min(len(a), len(b)) and a[c] == b[c]: c += 1
    if start is None and c == 0: c = 1
    ids = ([start] if start is not None else []) + b; first = c + (1 if start is not None else 0)
    if len(ids) > MAXT:                                   # cut the context from the left, keep the start token
        cut = len(ids) - MAXT; keep = [start] if start is not None else []
        ids = keep + ids[len(keep) + cut:]; first = max(len(keep) + 1, first - cut)
    return ids, first
def run(fwd, jobs, budget):
    out = [0.0] * len(jobs); order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][0])); i = 0
    while i < len(order):
        batch = [order[i]]; L = len(jobs[order[i]][0]); i += 1
        while i < len(order) and (len(batch) + 1) * max(L, len(jobs[order[i]][0])) <= budget and len(batch) < 64:
            L = max(L, len(jobs[order[i]][0])); batch.append(order[i]); i += 1
        x = torch.zeros(len(batch), L, dtype=torch.long)
        for r, j in enumerate(batch): x[r, :len(jobs[j][0])] = torch.tensor(jobs[j][0])
        with torch.no_grad():
            lg = fwd(x.cuda())
            for r, j in enumerate(batch):
                ids, first = jobs[j]; tgt = torch.tensor(ids[first:], device=lg.device)
                lp = torch.log_softmax(lg[r, first - 1:len(ids) - 1].float(), -1); out[j] = float(lp.gather(1, tgt[:, None]).sum())
        del lg
    return out
def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--hf"); g.add_argument("--epode")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--trust-remote-code", action="store_true"); ap.add_argument("--bos", default="auto"); ap.add_argument("--budget", type=int, default=16000)
    a = ap.parse_args()
    fwd, enc, start, info = load_hf(a.hf, a.trust_remote_code, a.bos) if a.hf else load_epode(a.epode)
    items = []
    for p in sorted(glob.glob(os.path.join(a.data, "*.jsonl"))):
        rs = [json.loads(l) for l in open(p, encoding="utf-8")]; items += rs[:a.limit] if a.limit else rs
    t0 = time.time(); jobs = []
    for it in items:
        for o in it["options"]:
            jobs.append(plan(enc, start, it["context"], o)); jobs.append(plan(enc, start, CUE[it["task"]], o))
    ll = run(fwd, jobs, a.budget); rows = []
    with open(a.out + ".items.jsonl", "w") as fo:
        for k, it in enumerate(items):
            full = ll[8 * k:8 * k + 8:2]; blind = ll[8 * k + 1:8 * k + 8:2]; nb = [len(o.encode("utf-8")) for o in it["options"]]
            pick = lambda s: max(range(4), key=lambda i: s[i])
            ch = dict(raw=pick(full), per_byte=pick([f / n for f, n in zip(full, nb)]), pmi=pick([f - b for f, b in zip(full, blind)]))
            row = dict(id=it["id"], task=it["task"], lang=it["lang"], domain=it["domain"], gold=it["gold"], ll=[round(v, 3) for v in full],
                       blind=[round(v, 3) for v in blind], nb=nb, **{m: int(c == it["gold"]) for m, c in ch.items()})
            rows.append(row); fo.write(json.dumps(row) + "\n")
    res = dict(info, items=len(rows), seconds=round(time.time() - t0), tasks={})
    acc = lambda rs, m: round(sum(r[m] for r in rs) / max(1, len(rs)), 4)
    for t in sorted({r["task"] for r in rows}):
        tr = [r for r in rows if r["task"] == t]
        res["tasks"][t] = dict(n=len(tr), headline=HEAD[t], acc=acc(tr, HEAD[t]), raw=acc(tr, "raw"), per_byte=acc(tr, "per_byte"), pmi=acc(tr, "pmi"),
                               by_lang={L: dict(n=len([r for r in tr if r["lang"] == L]), acc=acc([r for r in tr if r["lang"] == L], HEAD[t])) for L in ("en", "zh")})
    T = res["tasks"]; res["overall"] = dict(acc=round(sum(v["acc"] for v in T.values()) / len(T), 4), score=round((sum(v["acc"] for v in T.values()) / len(T) - 0.25) / 0.75, 4))
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(res["overall"]), {t: [v["acc"], v["raw"], v["per_byte"], v["pmi"]] for t, v in T.items()}, f"{res['seconds']}s")
if __name__ == "__main__":
    main()
