#!/usr/bin/env python3
"""heldout_bpb.py: bits per byte of a causal LM on an Epode held-out split (tokenizer-free, comparable across models).

  python heldout_bpb.py --hf MODEL_DIR_OR_REPO  --split dev_v1 --out res.json [--trust-remote-code] [--bos auto|none|ID]
  python heldout_bpb.py --epode CKPT.pt         --split dev_v1 --out res.json      (Odyssey checkpoints; see load_epode)

Each document's stored text (already cut to <= 6,000 UTF-8 bytes by build_split.py) is scored in one forward pass after one
start token (the model's BOS; else its EOS/end-of-text; --bos none scores from the first token, which drops that token's loss).
BPB = sum of token NLL in bits / UTF-8 bytes of the text. Per domain: the byte-weighted BPB and a 95% bootstrap interval over
documents (1,000 resamples, seed 0); "macro" is the plain mean of the domain BPBs, so large domains do not dominate.
Rows per document go to OUT.docs.jsonl (id, domain, nll_bits, bytes, tokens) for paired comparisons (compare.py)."""
import argparse, glob, json, math, os, random, sys, time
import torch

LN2 = math.log(2)


def load_hf(path, trust, bos):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=trust).cuda().eval()
    if bos == "auto":
        start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    else:
        start = None if bos == "none" else int(bos)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    ctx = getattr(m.config, "max_position_embeddings", 4096) or 4096
    return (lambda x: m(x, use_cache=False).logits), enc, start, ctx, dict(kind="hf", model=path, start_token=start)


def load_epode(ck):
    # Odyssey checkpoints load through the evaluation harness of the epode repository (odyssey/evaluation/harness):
    # EPODE_HARNESS = that directory, EPODE_TOKENIZER = the tokenizer JSON, EPODE_MODEL_CONFIG = the model config JSON.
    sys.path.insert(0, os.environ["EPODE_HARNESS"])
    from flag_eval_build import build
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ["EPODE_TOKENIZER"])
    m = build(ck, os.environ["EPODE_MODEL_CONFIG"])
    out = lambda x: m(x).logits
    return out, (lambda s: tok.encode(s, add_special_tokens=False).ids), 0, 4096, dict(kind="epode", model=ck, start_token=0)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hf"); g.add_argument("--epode")
    ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--trust-remote-code", action="store_true"); ap.add_argument("--bos", default="auto")
    a = ap.parse_args()
    fwd, enc, start, ctx, info = load_hf(a.hf, a.trust_remote_code, a.bos) if a.hf else load_epode(a.epode)
    docs = []
    for p in sorted(glob.glob(os.path.join(a.split, "*.jsonl"))):
        docs += [json.loads(l) for l in open(p, encoding="utf-8")]
    t0, rows, over = time.time(), [], 0
    with open(a.out + ".docs.jsonl", "w") as fo:
        for i, r in enumerate(docs):
            ids = enc(r["text"])
            full = ([start] if start is not None else []) + ids
            if len(full) > ctx:
                over += 1; full = full[:ctx]           # never expected with 6,000-byte docs; counted and reported
            x = torch.tensor([full], device="cuda")
            with torch.no_grad():
                lg = fwd(x)[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum").item() / LN2
            row = dict(id=r["id"], domain=r["domain"], nll_bits=nll, bytes=r["bytes"], tokens=len(ids))
            rows.append(row); fo.write(json.dumps(row) + "\n")
            if i % 500 == 0:
                print(f"{i}/{len(docs)} {time.time() - t0:.0f}s", flush=True)
    res = dict(info, split=os.path.basename(os.path.normpath(a.split)), docs=len(rows), truncated_docs=over,
               seconds=round(time.time() - t0), domains={})
    rng = random.Random(0)
    for d in sorted({r["domain"] for r in rows}):
        rs = [r for r in rows if r["domain"] == d]
        bpb = sum(r["nll_bits"] for r in rs) / sum(r["bytes"] for r in rs)
        bs = []
        for _ in range(1000):
            s = [rs[rng.randrange(len(rs))] for _ in rs]
            bs.append(sum(r["nll_bits"] for r in s) / sum(r["bytes"] for r in s))
        bs.sort()
        res["domains"][d] = dict(docs=len(rs), bpb=round(bpb, 4), ci95=[round(bs[24], 4), round(bs[974], 4)],
                                 bytes_per_token=round(sum(r["bytes"] for r in rs) / max(1, sum(r["tokens"] for r in rs)), 3))
    res["macro_bpb"] = round(sum(v["bpb"] for v in res["domains"].values()) / len(res["domains"]), 4)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({d: v["bpb"] for d, v in res["domains"].items()}), "macro", res["macro_bpb"])


if __name__ == "__main__":
    main()
