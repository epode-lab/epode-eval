#!/usr/bin/env python3
"""leak_scan.py OUT.json TOKENIZER.json DATA_DIR SHARD_GLOB [SHARD_GLOB ...] (2026-12-22): did Odyssey's training data contain world_v1 text?
Every world_v1 document is tokenized with the Odyssey tokenizer; its 25-token sequences (about 100 characters) are hashed. The training
shards (uint16 token ids, *.u16) are streamed and every 25-token window is hashed the same way. Per document: share of its distinct
25-token sequences that occur somewhere in the scanned shards. A high share means the text (or a copy of it) was in training data.
CPU only, 16 worker processes at nice 19; shards are read once."""
import sys, json, glob, os, numpy as np
from multiprocessing import Pool
N = 25; P = np.uint64(1000003)
def hashes(t):
    t = np.asarray(t, dtype=np.uint64)
    if len(t) < N: return np.zeros(0, np.uint64)
    h = np.zeros(len(t) - N + 1, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(N): h = h * P + t[k:len(t) - N + 1 + k] + np.uint64(1)
    return h
def scan(path):
    a = np.memmap(path, dtype=np.uint16, mode="r"); found = []; step = 50_000_000
    for s in range(0, len(a), step):
        h = hashes(a[s:s + step + N - 1]); i = np.searchsorted(TGT, h); i[i >= len(TGT)] = 0
        found.append(np.unique(h[TGT[i] == h]))
    return np.unique(np.concatenate(found)) if found else np.zeros(0, np.uint64)
if __name__ == "__main__":
    out, tok_file, data_dir, globs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok_file); docs = {}
    for p in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        for l in open(p):
            d = json.loads(l); docs[d["id"]] = (d["domain"], np.unique(hashes(tk.encode(d["text"], add_special_tokens=False).ids)))
    TGT = np.unique(np.concatenate([h for _, h in docs.values()]))
    shards = sorted(f for g in globs for f in glob.glob(g)); print(len(TGT), "target hashes;", len(shards), "shards", flush=True)
    with Pool(16, initializer=os.nice, initargs=(19,)) as pool:
        hit = np.unique(np.concatenate([h for h in pool.imap_unordered(scan, shards)]))
    per = {}
    for i, (dom, h) in docs.items():
        per[i] = (dom, float(np.isin(h, hit).mean()) if len(h) else 0.0)
    doms = sorted({d for d, _ in per.values()}); summ = {}
    for dom in doms:
        v = np.array([s for d, s in per.values() if d == dom])
        summ[dom] = dict(docs=len(v), mean_overlap=round(float(v.mean()), 4), over_10pct=int((v > 0.1).sum()), over_50pct=int((v > 0.5).sum()))
        print(dom, summ[dom], flush=True)
    json.dump(dict(n=N, shards=shards, domains=summ, docs={i: round(s, 4) for i, (d, s) in per.items() if s > 0}), open(out, "w"), indent=1)
