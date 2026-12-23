#!/usr/bin/env python3
"""world_score.py: one teacher-forced pass of a causal LM over the world_v1 held-out set, several statistics per byte (2026-12-21).

  python world_score.py --hf MODEL_DIR_OR_REPO --data DIR --out OUT_PREFIX [--trust-remote-code] [--bos auto|none|ID] [--limit N]
  python world_score.py --epode CKPT.pt        --data DIR --out OUT_PREFIX      (Odyssey checkpoints; see load_epode)

Same windowing as disc_bpb.py: every document (<= 16,000 UTF-8 bytes) after one start token (--bos none for models trained without
one; their first token then leaves numerator and denominator), 4,096-token window moving by 2,048 tokens.

From the same forward pass, per token: bits (NLL), rank of the true token, the model's top probability and the entropy of its
distribution. Token statistics are mapped to the UTF-8 bytes of the token's character span, so every summary is per byte and can be
compared across tokenizers:
  bpb          bits per byte (compression; lower is better)
  top1 / top5  share of bytes whose token was the model's first choice / among its first five
  mrr          byte-weighted mean reciprocal rank of the true token
  ent_bpb      the model's own expected bits per byte (entropy); bpb - ent_bpb is its calibration gap
  wrong_conf   mean top probability on bytes whose token was not the first choice (confident mistakes; lower is better)
Outputs
  OUT_PREFIX.json        per domain: the summaries above, 95 % bootstrap interval of bpb over documents, bytes per token
  OUT_PREFIX.docs.jsonl  per document: the sums behind those summaries
  OUT_PREFIX.bytes.npz   per document, per byte: bits (float16), entropy bits (float16), flags (uint8: 1 = top-1, 2 = top-5).
                         world_context.py builds the rare-word and position analyses from these."""
import argparse, glob, json, math, os, random, sys, time
import numpy as np
import torch

LN2 = math.log(2)
W, S = 4096, 2048


def load_hf(path, trust, bos):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=trust).cuda().eval()
    start = (tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id) if bos == "auto" else (None if bos == "none" else int(bos))
    def enc(s):
        e = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        return e["input_ids"], [tuple(o) for o in e["offset_mapping"]]
    return (lambda x: m(x, use_cache=False).logits), enc, start, dict(kind="hf", model=path, start_token=start)


def load_epode(ck):
    # Odyssey checkpoints load through the evaluation harness of the epode repository (odyssey/evaluation/harness):
    # EPODE_HARNESS = that directory, EPODE_TOKENIZER = the tokenizer JSON, EPODE_MODEL_CONFIG = the model config JSON.
    sys.path.insert(0, os.environ["EPODE_HARNESS"])
    from flag_eval_build import build
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ["EPODE_TOKENIZER"])
    m = build(ck, os.environ["EPODE_MODEL_CONFIG"])
    def enc(s):
        e = tok.encode(s, add_special_tokens=False)
        return e.ids, list(e.offsets)
    return (lambda x: m(x).logits), enc, 0, dict(kind="epode", model=ck, start_token=0)


def _stats(lg, t):
    """Per position: bits of the true token t, its rank (1 = first choice), the top probability, the entropy in bits; lg = logits [n, V]."""
    lp = torch.log_softmax(lg.float(), -1); tgt = lp.gather(1, t[:, None])
    return torch.stack([-tgt[:, 0] / LN2, (lp > tgt).sum(-1).float() + 1, lp.max(-1).values.exp(), -(lp.exp() * lp).sum(-1) / LN2])


# 2026-12-21: compiled into a few fused kernels, 10-35x faster than eager on a 152k vocabulary (same ranks, bits within 4e-6); WS_COMPILE=0 turns it off
STATS = torch.compile(_stats, dynamic=True) if os.environ.get("WS_COMPILE", "1") != "0" else _stats


def stats_of(lg, t):
    return STATS(lg, t).double().cpu() if lg.shape[0] else torch.zeros(4, 0, dtype=torch.float64)


def token_stats(fwd, full):
    """For full[1:] given the tokens before: bits, rank of the true token (1 = first choice), top probability, entropy in bits."""
    n = len(full); out = torch.zeros(4, n - 1, dtype=torch.float64); done = 0; p = 0
    while done < n - 1:
        x = torch.tensor([full[p:p + W]], device="cuda")
        with torch.no_grad():
            st = stats_of(fwd(x)[0, :-1], x[0, 1:])
        lo = done - p                                                           # first target not yet scored
        out[:, done:p + x.shape[1] - 1] = st[:, lo:]
        done = p + x.shape[1] - 1
        p += S
    return out


BATCH_TOKENS = int(os.environ.get("WS_BATCH_TOKENS", "12288"))   # 0 = one document per forward pass (the original path)


def stats_many(fwd, fulls, budget):
    """token_stats for many documents (2026-12-21, for speed). Documents that fit one window are sorted by length and run together,
    right-padded with token 0, at most `budget` tokens per forward pass. Causal attention means padding after a document cannot change
    its own positions, so the statistics are those of token_stats up to bf16 kernel noise. Longer documents use token_stats itself."""
    out = [None] * len(fulls)
    short = sorted((k for k, f in enumerate(fulls) if len(f) <= W), key=lambda k: len(fulls[k])) if budget else []
    for k, f in enumerate(fulls):
        if not budget or len(f) > W:
            out[k] = token_stats(fwd, f)
    b = 0
    while b < len(short):
        e = b + 1
        while e < len(short) and (e - b + 1) * len(fulls[short[e]]) <= budget:
            e += 1
        grp = short[b:e]; L = len(fulls[grp[-1]])
        x = torch.tensor([fulls[k] + [0] * (L - len(fulls[k])) for k in grp], device="cuda")
        with torch.no_grad():
            lg = fwd(x)
            for r, k in enumerate(grp):
                n = len(fulls[k])
                out[k] = stats_of(lg[r, :n - 1], x[r, 1:n])
            del lg
        b = e
    return out


def to_bytes(text, offsets, st):
    """Per byte: bits and entropy (a token's value spread evenly over its bytes), rank and top probability (copied to each byte)."""
    # 2026-12-21: vectorised (the per-token Python loop took most of the run time); same arithmetic in the same order
    cp = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    cb = np.zeros(len(text) + 1, dtype=np.int64)
    np.cumsum(1 + (cp >= 0x80) + (cp >= 0x800) + (cp >= 0x10000), out=cb[1:])  # UTF-8 bytes per character
    nb = int(cb[-1]); bits = np.zeros(nb); ent = np.zeros(nb); rank = np.zeros(nb); pmax = np.zeros(nb)
    m = min(len(offsets), st.shape[1])
    if m == 0:
        return bits, ent, rank, pmax
    o = np.asarray(offsets[:m], dtype=np.int64).reshape(m, 2); sv = st[:, :m].numpy()
    b_, r_, p_, e_ = sv[0], sv[1], sv[2], sv[3]
    a = cb[np.minimum(o[:, 0], len(text))]; z = cb[np.minimum(o[:, 1], len(text))]; L = z - a; pos = L > 0
    Lp = L[pos]
    idx = np.repeat(a[pos], Lp) + (np.arange(int(Lp.sum())) - np.repeat(np.cumsum(Lp) - Lp, Lp))
    np.add.at(bits, idx, np.repeat(b_[pos] / Lp, Lp)); np.add.at(ent, idx, np.repeat(e_[pos] / Lp, Lp))
    np.maximum.at(rank, idx, np.repeat(r_[pos], Lp)); pmax[idx] = np.repeat(p_[pos], Lp)
    if (~pos).any():                                                            # zero-width token: charge the byte just before it
        last = np.maximum.accumulate(np.where(pos, z, 0))                       # end of the latest token with bytes (ends never go back)
        k = np.maximum(0, np.minimum(last[~pos], nb) - 1)
        np.add.at(bits, k, b_[~pos]); np.add.at(ent, k, e_[~pos]); np.maximum.at(rank, k, r_[~pos])
    return bits, ent, rank, pmax


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--hf"); g.add_argument("--epode")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--trust-remote-code", action="store_true"); ap.add_argument("--bos", default="auto")
    a = ap.parse_args()
    fwd, enc, start, info = load_hf(a.hf, a.trust_remote_code, a.bos) if a.hf else load_epode(a.epode)
    docs = []
    for p in sorted(glob.glob(os.path.join(a.data, "*.jsonl"))):
        d = [json.loads(l) for l in open(p, encoding="utf-8")]
        docs += d[:a.limit] if a.limit else d
    t0, rows, arrs = time.time(), [], {}
    batch = BATCH_TOKENS if (a.hf and BATCH_TOKENS > 0) else 0                   # Odyssey (--epode) stays one document at a time
    with open(a.out + ".docs.jsonl", "w") as fo:
      for c0 in range(0, len(docs), 256):
        encs = [enc(r["text"]) for r in docs[c0:c0 + 256]]
        fulls = [([start] if start is not None else []) + e[0] for e in encs]
        sts = stats_many(fwd, fulls, batch)
        for i, r, (ids, offs), full, st in zip(range(c0, c0 + len(encs)), docs[c0:c0 + 256], encs, fulls, sts):
            skip = 0
            if start is None:                                                   # no start token: the first token has nothing to predict
                e0 = offs[0][1]; j = 1                                          # it from, so its bytes leave numerator AND denominator.
                while j < len(offs) and offs[j][1] <= e0: j += 1                # A byte-level tokenizer can split the first character into several
                skip = len(r["text"][:e0].encode("utf-8")); offs = offs[j:]     # tokens with the same span: they go with it (2026-12-21; before, their
                st = st[:, j - 1:]                                              # bits stayed in the total but not in the byte arrays, and the check failed)
            bits, ent, rank, pmax = to_bytes(r["text"], offs, st)
            ok = slice(skip, None); nb = len(bits) - skip
            top1 = rank[ok] == 1; top5 = (rank[ok] >= 1) & (rank[ok] <= 5); wrong = rank[ok] > 1
            row = dict(id=r["id"], domain=r["domain"], bits=float(st[0].sum()), bytes=nb, tokens=len(ids), ent_bits=float(ent[ok].sum()),
                       top1_bytes=int(top1.sum()), top5_bytes=int(top5.sum()), rr_bytes=float((1.0 / np.maximum(rank[ok], 1)).sum()),
                       wrong_bytes=int(wrong.sum()), wrong_conf_sum=float(pmax[ok][wrong].sum()))
            assert abs(bits[ok].sum() - row["bits"]) < 1e-3 * max(1.0, row["bits"]), (r["id"], bits[ok].sum(), row["bits"])
            rows.append(row); fo.write(json.dumps(row) + "\n")
            fl = (rank == 1).astype(np.uint8) + 2 * ((rank >= 1) & (rank <= 5)).astype(np.uint8)
            b16 = bits.astype(np.float16); e16 = ent.astype(np.float16)
            if skip:
                b16[:skip] = np.nan; e16[:skip] = np.nan; fl[:skip] = 255
            arrs[r["id"]] = (b16, e16, fl)
            if i % 200 == 0:
                print(f"{i}/{len(docs)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(a.out + ".bytes.npz", ids=np.array(list(arrs)), **{f"b{k}": v[0] for k, v in enumerate(arrs.values())},
                        **{f"e{k}": v[1] for k, v in enumerate(arrs.values())}, **{f"f{k}": v[2] for k, v in enumerate(arrs.values())})
    res = dict(info, data=os.path.basename(os.path.normpath(a.data)), docs=len(rows), seconds=round(time.time() - t0), window=W, stride=S, domains={})
    rng = random.Random(0)
    for d in sorted({r["domain"] for r in rows}):
        rs = [r for r in rows if r["domain"] == d]; B = sum(r["bytes"] for r in rs); sm = lambda k: sum(r[k] for r in rs)
        bs = []
        for _ in range(1000):
            s = [rs[rng.randrange(len(rs))] for _ in rs]
            bs.append(sum(r["bits"] for r in s) / sum(r["bytes"] for r in s))
        bs.sort()
        res["domains"][d] = dict(docs=len(rs), bpb=round(sm("bits") / B, 5), ci95=[round(bs[24], 5), round(bs[974], 5)], top1=round(sm("top1_bytes") / B, 5),
                                 top5=round(sm("top5_bytes") / B, 5), mrr=round(sm("rr_bytes") / B, 5), ent_bpb=round(sm("ent_bits") / B, 5),
                                 wrong_conf=round(sm("wrong_conf_sum") / max(1, sm("wrong_bytes")), 5), bytes_per_token=round(B / max(1, sm("tokens")), 3))
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print(json.dumps({d: [v["bpb"], v["top1"]] for d, v in res["domains"].items()}), f"{res['seconds']}s")


if __name__ == "__main__":
    main()
