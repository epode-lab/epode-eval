#!/usr/bin/env python3
"""world_context.py (2026-12-22): layer B of the Epode ability benchmark, "learning from the context in front of you", computed from the
per-byte arrays that world_score.py already wrote for every model (CPU only, no new model run). Every document is newer than every
model's training data, so the information measured here can only come from earlier in the same document, not from memorised training text.

  python world_context.py DATA_DIR RESULTS_DIR NAME [NAME ...]

Per model, over the 10,011 cleaned world_v1 documents:
  rare repeat   words of 6+ letters that occur in at most 3 of the 10,011 documents (names, new terms, identifiers) and appear at least twice
                in a document. bpb_first = bits per byte on their first occurrence, bpb_rep = on later occurrences, top1_rep = share of the
                later-occurrence bytes the model predicted as its first choice, copy_gain = 1 - bpb_rep / bpb_first (how much of the cost of a
                new word disappears once the document has shown it). Mostly a measure of in-context copying (induction).
  position      bits per byte in bytes 0-500, 500-2,000, 2,000-6,000 and 6,000+ of each document, and ctx_gain = 1 - bpb[2000:6000] / bpb[0:500]
                on the documents that reach 6,000 bytes (the same documents for every model).
Bytes a model could not score (first token without a start token) are left out for that model only."""
import sys, json, glob, os, re, collections, math
import numpy as np
data, res, names = sys.argv[1], sys.argv[2], sys.argv[3:]
docs = {}
for p in sorted(glob.glob(os.path.join(data, "*.jsonl"))):
    for l in open(p, encoding="utf-8"):
        d = json.loads(l); docs[d["id"]] = d["text"]
WR = re.compile(r"[A-Za-z][A-Za-z0-9_]{5,}")
df = collections.Counter()
for t in docs.values():
    df.update({w.lower() for w in WR.findall(t)})
rare = {w for w, c in df.items() if c <= 3}
spans = {}                                                      # id -> list of (byte_start, byte_end, is_first)
for i, t in docs.items():
    cb = np.zeros(len(t) + 1, dtype=np.int64)
    if t:
        cp = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32); np.cumsum(1 + (cp >= 0x80) + (cp >= 0x800) + (cp >= 0x10000), out=cb[1:])
    seen = collections.Counter(); occ = []
    allw = [(m.start(), m.end(), m.group().lower()) for m in WR.finditer(t)]
    cnt = collections.Counter(w for _, _, w in allw)
    for s, e, w in allw:
        if w in rare and cnt[w] >= 2:
            occ.append((int(cb[s]), int(cb[e]), seen[w] == 0)); seen[w] += 1
    spans[i] = occ
long_ids = {i for i, t in docs.items() if len(t.encode("utf-8")) >= 6000}
B = [(0, 500), (500, 2000), (2000, 6000), (6000, 10**9)]
out = {}
for n in names:
    z = np.load(os.path.join(res, n + ".bytes.npz")); idx = {k: j for j, k in enumerate(z["ids"].tolist())}
    acc = dict(fb=0.0, fn=0, rb=0.0, rn=0, rt=0); pos = [[0.0, 0] for _ in B]; lpos = [[0.0, 0] for _ in B]; miss = 0
    for i in docs:
        if i not in idx: miss += 1; continue
        j = idx[i]; b = z[f"b{j}"].astype(np.float64); f = z[f"f{j}"]
        ok = ~np.isnan(b)
        for s, e, first in spans[i]:
            m = ok[s:e]
            if not m.any(): continue
            bb = b[s:e][m].sum(); nb = int(m.sum())
            if first: acc["fb"] += bb; acc["fn"] += nb
            else: acc["rb"] += bb; acc["rn"] += nb; acc["rt"] += int((f[s:e][m] & 1).sum())
        for k, (lo, hi) in enumerate(B):
            seg = b[lo:hi]; mk = ~np.isnan(seg)
            pos[k][0] += seg[mk].sum(); pos[k][1] += int(mk.sum())
            if i in long_ids: lpos[k][0] += seg[mk].sum(); lpos[k][1] += int(mk.sum())
    bf, br = acc["fb"] / acc["fn"], acc["rb"] / acc["rn"]
    lp = [p[0] / p[1] for p in lpos]
    out[n] = dict(missing_docs=miss, rare_first_bytes=acc["fn"], rare_rep_bytes=acc["rn"], bpb_first=round(bf, 4), bpb_rep=round(br, 4),
                  copy_gain=round(1 - br / bf, 4), top1_rep=round(acc["rt"] / acc["rn"], 4),
                  bpb_by_position={f"{lo}-{hi if hi < 10**9 else 'end'}": round(p[0] / p[1], 4) for (lo, hi), p in zip(B, pos)},
                  long_docs=len(long_ids), long_bpb_by_position=[round(v, 4) for v in lp], ctx_gain=round(1 - lp[2] / lp[0], 4))
    print(n, json.dumps({k: v for k, v in out[n].items() if k not in ("bpb_by_position",)}), flush=True)
json.dump(dict(rare_word_types=len(rare), documents=len(docs), models=out), open(os.path.join(res, "context_b.json"), "w"), indent=1)
