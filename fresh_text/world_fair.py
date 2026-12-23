#!/usr/bin/env python3
"""world_fair.py DATA_DIR RESULTS_DIR NAME [NAME ...] (2026-12-22): fairness audit and fair headline of world_v1, from the per-byte arrays.
Checks
  window    longest document in tokens per model: every document must fit one 4,096-token window for every model, otherwise models with
            a larger vocabulary see more context
  context   every model must see the same text before every scored byte: each document is cut where the tokenizer that needs the most
            tokens reaches 4,095 tokens (all models then score those bytes inside their first window, with the whole document start as
            context); the rest of a long document is left out for all models
  bytes     the same bytes for every model: bytes that any model could not score (first token without a start token), plus the first 64
            bytes of every document, are left out for all models (the start of a document is a different task)
  fresh     documents that are not new are left out of the headline: en_wiki_old (articles created before 2018, kept as a memorisation
            probe) and arXiv papers whose identifier is older than 2026
Headline (fair_bpb): mean over the remaining domains of the domain's bits per byte on the common bytes; also the mean rank over domains
and the share of documents on which the model beats each other model (paired, so document difficulty cancels)."""
import sys, json, glob, os, re, collections
import numpy as np
data, res, names = sys.argv[1], sys.argv[2], sys.argv[3:]
docs = {}
for p in sorted(glob.glob(os.path.join(data, "*.jsonl"))):
    for l in open(p, encoding="utf-8"):
        d = json.loads(l); docs[d["id"]] = d
def fresh(d):
    if d["domain"] == "en_wiki_old": return False
    if d["domain"].startswith("arxiv"):
        m = re.match(r"(\d{2})\d{2}\.\d+", d["id"].split(":", 1)[1]); return bool(m) and int(m.group(1)) >= 26
    return True
keep = [i for i, d in docs.items() if fresh(d)]
print("documents", len(docs), "fresh", len(keep), "left out", collections.Counter(docs[i]["domain"] for i in docs if i not in set(keep)))
# The tokenizer of each NAME: WF_TOKENIZERS = a JSON file {"NAME": "tokenizer.json or Hugging Face model dir", ...}; a NAME that
# is not listed is looked up as a model directory under WF_MODELS_DIR (default ./models).
TOK = json.load(open(os.environ["WF_TOKENIZERS"])) if os.environ.get("WF_TOKENIZERS") else {}
def tok_path(n):
    return TOK.get(n, os.path.join(os.environ.get("WF_MODELS_DIR", "models"), n))
cut = {i: len(d["text"].encode("utf-8")) for i, d in docs.items()}
for n in names:                                                   # byte where this tokenizer reaches 4,095 tokens
    p = tok_path(n)
    if p.endswith(".json"):
        from tokenizers import Tokenizer; tk = Tokenizer.from_file(p); offs = lambda t: tk.encode(t, add_special_tokens=False).offsets
    else:
        # a tokenizer that ships its own code loads only with WF_TRUST_REMOTE_CODE=1 (local model directories you have read)
        from transformers import AutoTokenizer; tk = AutoTokenizer.from_pretrained(p, trust_remote_code=os.environ.get("WF_TRUST_REMOTE_CODE") == "1")
        offs = lambda t: tk(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for i in keep:
        t = docs[i]["text"]; o = offs(t)
        if len(o) > 4094:
            cut[i] = min(cut[i], len(t[:o[4094][0]].encode("utf-8")))
print("documents cut to fit one 4,095-token window for every tokenizer:", sum(cut[i] < len(docs[i]["text"].encode("utf-8")) for i in keep),
      "; bytes kept", round(sum(cut[i] for i in keep) / sum(len(docs[i]["text"].encode("utf-8")) for i in keep), 3))
Z = {n: np.load(os.path.join(res, n + ".bytes.npz")) for n in names}
IDX = {n: {k: j for j, k in enumerate(z["ids"].tolist())} for n, z in Z.items()}
for n in names:                                                   # window check from the per-document token counts
    toks = [json.loads(l)["tokens"] for l in open(os.path.join(res, n + ".docs.jsonl"))]
    print(f"{n:28s} longest document {max(toks)} tokens; over 4,095: {sum(t > 4095 for t in toks)} documents")
dom_bits = {n: collections.defaultdict(float) for n in names}; dom_bytes = collections.defaultdict(int); per_doc = {n: {} for n in names}
for i in keep:
    arrs = {n: Z[n][f"b{IDX[n][i]}"].astype(np.float64) for n in names}
    L = min(min(len(a) for a in arrs.values()), cut[i]); m = np.ones(L, bool); m[:64] = False
    for a in arrs.values(): m &= ~np.isnan(a[:L])
    nb = int(m.sum())
    if nb == 0: continue
    dom = docs[i]["domain"]; dom_bytes[dom] += nb
    for n, a in arrs.items():
        s = a[:L][m].sum(); dom_bits[n][dom] += s; per_doc[n][i] = s / nb
doms = sorted(dom_bytes)
fair = {n: {d: dom_bits[n][d] / dom_bytes[d] for d in doms} for n in names}
rank = {n: np.mean([sorted(names, key=lambda x: fair[x][d]).index(n) + 1 for d in doms]) for n in names}
print(f"\n{'model':28s} fair_bpb  mean_rank  (over {len(doms)} fresh domains, common bytes)")
for n in sorted(names, key=lambda x: np.mean(list(fair[x].values()))):
    print(f"{n:28s} {np.mean(list(fair[n].values())):.4f}   {rank[n]:.2f}")
print("\npaired document wins (row beats column, share of fresh documents)")
print(" " * 28 + "".join(f"{c[:10]:>11s}" for c in names))
for a in names:
    print(f"{a:28s}" + "".join(f"{np.mean([per_doc[a][i] < per_doc[b][i] for i in per_doc[a]]):11.3f}" if a != b else f"{'-':>11s}" for b in names))
json.dump(dict(fresh_docs=len(keep), domains=doms, fair_bpb={n: {d: round(v, 5) for d, v in fair[n].items()} for n in names},
               fair_macro={n: round(float(np.mean(list(fair[n].values()))), 5) for n in names}, mean_rank={n: round(float(r), 3) for n, r in rank.items()}),
          open(os.path.join(res, "world_fair.json"), "w"), indent=1)
