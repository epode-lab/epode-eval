"""Model backends. Every backend answers a batch of conversations greedily and reports whether each reply ended by itself.

    chat(convs, max_new, tools=None) -> [Reply(text, stopped, tool_calls, n_tokens, error, detail)]
      convs: list of message lists [{"role": "system" | "user" | "assistant" | "tool", "content": ...}, ...]
      tools: None, or one list of OpenAI-style function definitions per conversation (function-calling tasks)

A request that fails is never turned into an empty answer: its Reply carries error = "timeout" (no answer within the time limit) or
"server_error" (connection refused or reset, HTTP error, unreadable response), with the reason in detail. The runner counts these
apart from wrong answers.

HFBackend      a local Hugging Face model (transformers), the model's own chat template, batched left-padded greedy generation under a
               token budget. Code shipped with a model (custom architectures such as Epode) runs only with trust_remote_code=True,
               and for a model id on the Hub only together with revision = a full commit hash
OpenAIBackend  any OpenAI-compatible server (vLLM, SGLang, TGI, llama.cpp server, epode-inference, hosted APIs), /v1/chat/completions,
               temperature 0, concurrent requests; native tool calls are returned as tool_calls
CallableBackend wraps a Python function (for in-process models such as a training job's current weights)
"""
import json, os, re, socket, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

TIMEOUT, SERVER_ERROR = "timeout", "server_error"


@dataclass
class Reply:
    text: str
    stopped: bool
    tool_calls: list = field(default=None)
    n_tokens: int = 0
    error: str = None          # None, "timeout" or "server_error": the request failed, so there is no answer to score
    detail: str = ""


def check_remote_code(path, trust_remote_code, revision):
    """Code from a model repository runs only when asked for, and code from the Hub only at a fixed commit."""
    if not trust_remote_code or os.path.isdir(path): return
    if not (revision and re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError(f"trust_remote_code for the Hub model {path!r} needs revision = the full 40-character commit hash of the code you "
                         "reviewed (a branch or tag can change under you); a local directory needs no revision")


class HFBackend:
    def __init__(self, path, dtype="bfloat16", device="cuda", trust_remote_code=False, budget_tokens=64000, max_batch=64, chat_template=None,
                 revision=None):
        check_remote_code(path, trust_remote_code, revision)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch; self.name = path; self.revision = revision; self.trust_remote_code = bool(trust_remote_code)
        kw = dict(trust_remote_code=bool(trust_remote_code), **({"revision": revision} if revision else {}))
        self.tok = AutoTokenizer.from_pretrained(path, **kw)
        if chat_template: self.tok.chat_template = open(chat_template).read() if os.path.exists(chat_template) else chat_template
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype), **kw).to(device).eval()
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
    def __init__(self, base_url, model, api_key_env="OPENAI_API_KEY", concurrency=32, timeout=1800, extra=None, retries=4, backoff=3.0):
        """base_url may list several replicas of the same model, comma-separated: requests are spread over them (data parallel).
        A failed request is tried again `retries` times (the next replica each time), waiting backoff x attempt seconds in between."""
        self.urls = [u.strip().rstrip("/") + "/chat/completions" for u in base_url.split(",") if u.strip()]; self.model = model; self.name = model
        self.key = os.environ.get(api_key_env, ""); self.conc, self.timeout, self.extra = concurrency, timeout, extra or {}
        self.retries, self.backoff = retries, backoff

    def served_weights(self):
        """The SHA-256 of the weights the server reports for this model on GET /v1/models (epode-inference does, from the
        checkpoint's manifest), or None. Every replica must report the same weights."""
        import urllib.request
        seen = []
        for u in self.urls:
            try:
                with urllib.request.urlopen(u[: -len("/chat/completions")] + "/models", timeout=30) as r:
                    d = json.loads(r.read())
            except Exception:
                return None
            m = next((x for x in d.get("data", []) if x.get("id") == self.model), None)
            w = ((m or {}).get("checkpoint") or {}).get("sha256")
            if not w: return None
            seen.append(list(w))
        return seen[0] if seen and all(x == seen[0] for x in seen) else None

    @staticmethod
    def _calls(message):
        """tool_calls of a response message as [{"name", "arguments"}]. Arguments that are not a JSON object are the model's mistake,
        not the server's: the call is kept with arguments None and the text it wrote in "raw", and scores as a malformed call."""
        out = []
        for t in message.get("tool_calls") or []:
            fn = t.get("function") or {}; raw = fn.get("arguments")
            try: a = json.loads(raw or "{}") if isinstance(raw, str) or raw is None else raw
            except ValueError: a = None
            out.append(dict(name=fn.get("name"), arguments=a) if isinstance(a, dict) else dict(name=fn.get("name"), arguments=None, raw=raw))
        return out or None

    def _one(self, msgs, max_new, tools, k=0):
        body = dict(model=self.model, messages=msgs, max_tokens=max_new, temperature=0.0, **self.extra)
        if tools: body["tools"] = tools
        hdr = {"Content-Type": "application/json"}
        if self.key: hdr["Authorization"] = "Bearer " + self.key
        kind, detail = SERVER_ERROR, ""
        for a in range(self.retries + 1):
            url = self.urls[(k + a) % len(self.urls)]
            try:
                r = json.load(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdr), timeout=self.timeout))
                c = r["choices"][0]; m = c.get("message") or {}
                return Reply(m.get("content") or "", c.get("finish_reason") in ("stop", "tool_calls"), self._calls(m), (r.get("usage") or {}).get("completion_tokens", 0))
            except urllib.error.HTTPError as e:
                try: text = e.read().decode("utf-8", "replace")[:300]
                except Exception: text = ""
                kind, detail = SERVER_ERROR, f"HTTP {e.code}: {text}".strip()
                if e.code in (400, 401, 403, 404, 422): break          # the server refused this request: asking again changes nothing
            except Exception as e:
                reason = getattr(e, "reason", e)
                late = isinstance(e, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(e).lower()
                kind, detail = (TIMEOUT if late else SERVER_ERROR), f"{type(e).__name__}: {str(e)[:300]}"
            if a < self.retries: time.sleep(self.backoff * (a + 1))
        return Reply("", False, None, 0, error=kind, detail=detail)

    def chat(self, convs, max_new, tools=None, prefixes=None):
        if prefixes and any(prefixes): raise ValueError("answer prefixes need a backend that sees the rendered prompt (HFBackend)")
        tl = tools or [None] * len(convs)
        with ThreadPoolExecutor(self.conc * len(self.urls)) as ex: return list(ex.map(lambda a: self._one(a[1][0], max_new, a[1][1], a[0]), enumerate(zip(convs, tl, strict=True))))


class CallableBackend:
    """fn(convs, max_new, tools) -> list of (text, stopped) or Reply."""
    def __init__(self, fn, name="callable"):
        self.fn, self.name = fn, name

    def chat(self, convs, max_new, tools=None, prefixes=None):
        return [r if isinstance(r, Reply) else Reply(r[0], bool(r[1])) for r in self.fn(convs, max_new, tools)]
