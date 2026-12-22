"""Model backends. Every backend answers a batch of conversations greedily and reports whether each reply ended by itself.

    chat(convs, max_new, tools=None) -> [Reply(text, stopped, tool_calls, n_tokens)]
      convs: list of message lists [{"role": "system" | "user" | "assistant" | "tool", "content": ...}, ...]
      tools: None, or one list of OpenAI-style function definitions per conversation (function-calling tasks)

HFBackend      a local Hugging Face model (transformers; trust_remote_code for custom architectures such as Epode), the model's own
               chat template, batched left-padded greedy generation under a token budget
OpenAIBackend  any OpenAI-compatible server (vLLM, SGLang, TGI, llama.cpp server, hosted APIs), /v1/chat/completions, temperature 0,
               concurrent requests; native tool calls are returned as tool_calls
CallableBackend wraps a Python function (for in-process models such as a training job's current weights)
"""
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field


@dataclass
class Reply:
    text: str
    stopped: bool
    tool_calls: list = field(default=None)
    n_tokens: int = 0


class HFBackend:
    def __init__(self, path, dtype="bfloat16", device="cuda", trust_remote_code=True, budget_tokens=64000, max_batch=64, chat_template=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch; self.name = path
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
        if chat_template: self.tok.chat_template = open(chat_template).read() if os.path.exists(chat_template) else chat_template
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype), trust_remote_code=trust_remote_code).to(device).eval()
        self.dev = device; self.budget, self.max_batch = budget_tokens, max_batch
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        eos = eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
        if self.tok.eos_token_id is not None: eos = list(eos) + [self.tok.eos_token_id]
        self.eos = sorted(set(int(e) for e in eos))
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.eos[0] if self.eos else 0)

    def render(self, msgs, tools=None, prefix=""):
        ids = self.tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"): ids = ids["input_ids"]
        return list(ids) + (self.tok.encode(prefix, add_special_tokens=False) if prefix else [])

    def generate_ids(self, prompts, max_new):
        """Greedy continuation of token-id prompts. Returns [(new ids up to the first end id, stopped)] in input order."""
        torch = self.torch; order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i])); out = [None] * len(prompts); b = 0
        while b < len(order):
            L = len(prompts[order[b]]); n = max(1, min(self.max_batch, self.budget // (L + max_new))); idx = order[b:b + n]; b += n
            x = torch.full((len(idx), L), self.pad, dtype=torch.long); am = torch.zeros_like(x)
            for k, i in enumerate(idx): p = prompts[i]; x[k, L - len(p):] = torch.tensor(p); am[k, L - len(p):] = 1
            with torch.no_grad():
                o = self.model.generate(input_ids=x.to(self.dev), attention_mask=am.to(self.dev), max_new_tokens=max_new, do_sample=False,
                                        eos_token_id=self.eos or None, pad_token_id=self.pad)[:, L:].tolist()
            for k, i in enumerate(idx):
                ids = o[k]; cut = next((j for j, t in enumerate(ids) if t in self.eos), None)
                out[i] = (ids[:cut] if cut is not None else ids, cut is not None)
        return out

    def chat(self, convs, max_new, tools=None, prefixes=None):
        P = [self.render(c, (tools or [None] * len(convs))[i], (prefixes or [""] * len(convs))[i]) for i, c in enumerate(convs)]
        return [Reply(self.tok.decode(ids, skip_special_tokens=True), st, None, len(ids)) for ids, st in self.generate_ids(P, max_new)]


class OpenAIBackend:
    def __init__(self, base_url, model, api_key_env="OPENAI_API_KEY", concurrency=32, timeout=1800, extra=None):
        """base_url may list several replicas of the same model, comma-separated: requests are spread over them (data parallel)."""
        self.urls = [u.strip().rstrip("/") + "/chat/completions" for u in base_url.split(",") if u.strip()]; self.model = model; self.name = model
        self.key = os.environ.get(api_key_env, ""); self.conc, self.timeout, self.extra = concurrency, timeout, extra or {}

    def _one(self, msgs, max_new, tools, k=0):
        body = dict(model=self.model, messages=msgs, max_tokens=max_new, temperature=0.0, **self.extra)
        if tools: body["tools"] = tools
        hdr = {"Content-Type": "application/json"}
        if self.key: hdr["Authorization"] = "Bearer " + self.key
        for a in range(5):
            try:
                url = self.urls[(k + a) % len(self.urls)]
                r = json.load(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdr), timeout=self.timeout))
                c = r["choices"][0]; m = c.get("message") or {}
                calls = [dict(name=t["function"]["name"], arguments=json.loads(t["function"].get("arguments") or "{}")) for t in (m.get("tool_calls") or [])] or None
                return Reply(m.get("content") or "", c.get("finish_reason") in ("stop", "tool_calls"), calls, (r.get("usage") or {}).get("completion_tokens", 0))
            except Exception as e:
                err = e; time.sleep(3 * (a + 1))
        return Reply("", False, None, 0)

    def chat(self, convs, max_new, tools=None, prefixes=None):
        if prefixes and any(prefixes): raise ValueError("answer prefixes need a backend that sees the rendered prompt (HFBackend)")
        tl = tools or [None] * len(convs)
        with ThreadPoolExecutor(self.conc * len(self.urls)) as ex: return list(ex.map(lambda a: self._one(a[1][0], max_new, a[1][1], a[0]), enumerate(zip(convs, tl))))


class CallableBackend:
    """fn(convs, max_new, tools) -> list of (text, stopped) or Reply."""
    def __init__(self, fn, name="callable"):
        self.fn, self.name = fn, name

    def chat(self, convs, max_new, tools=None, prefixes=None):
        return [r if isinstance(r, Reply) else Reply(r[0], bool(r[1])) for r in self.fn(convs, max_new, tools)]
