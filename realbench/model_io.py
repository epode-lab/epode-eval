"""Model loading for the RealBench scorer: a forward function returning logits, an encoder and the start token.

load_hf(path, trust_remote_code, bos)  any Hugging Face causal LM; bos "auto" = the tokenizer's BOS (else its EOS), "none" = no start token
load_epode(checkpoint)                 an Epode training checkpoint through the project's evaluation port (EPODE_FLAG_EVAL = its folder)."""
import os, sys
import torch


def load_hf(path, trust, bos):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=trust).cuda().eval()
    start = (tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id) if bos == "auto" else (None if bos == "none" else int(bos))
    def enc(s):
        e = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        return e["input_ids"], [tuple(o) for o in e["offset_mapping"]]
    return (lambda x: m(x, use_cache=False).logits), enc, start, dict(kind="hf", model=path, start_token=start)


def load_epode(ck, flag_eval=os.environ.get("EPODE_FLAG_EVAL", "/opt/flag_eval"), tokenizer=os.environ.get("EPODE_TOKENIZER", "/opt/fd1t/tok/bpe65536_r1.json")):
    sys.path.insert(0, flag_eval)
    from flag_eval_build import build
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer); m = build(ck, os.path.join(flag_eval, "full_C.json"))
    def enc(s):
        e = tok.encode(s, add_special_tokens=False)
        return e.ids, list(e.offsets)
    return (lambda x: m(x).logits), enc, 0, dict(kind="epode", model=ck, start_token=0)
