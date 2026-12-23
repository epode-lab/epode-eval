"""BFCL v3 (single-turn, AST categories): loading and the leaderboard's matching rules."""
import json, os, re

CALL_CATS = ("simple", "multiple", "parallel", "parallel_multiple")
TYPE = {"dict": "object", "float": "number", "bool": "boolean", "str": "string", "int": "integer", "list": "array", "tuple": "array", "double": "number",
        "long": "integer", "String": "string", "Boolean": "boolean", "char": "string", "byte": "integer", "short": "integer", "ArrayList": "array",
        "HashMap": "object", "Array": "array", "any": None}


def norm_schema(s):
    """BFCL's Python / Java type names -> JSON Schema types (so that chat templates and servers accept the definitions)."""
    if isinstance(s, list): return [norm_schema(x) for x in s]
    if not isinstance(s, dict): return s
    o = {}
    for k, v in s.items():
        if k == "type" and isinstance(v, str):
            v = TYPE.get(v, v)
            if v is None: continue
        elif k == "properties" and isinstance(v, dict): v = {a: norm_schema(b) for a, b in v.items()}
        elif k in ("items", "additionalProperties"): v = norm_schema(v)
        o[k] = v
    return o


def load_items(root=None):
    def rd(rel):
        if root: return open(os.path.join(root, rel))
        from huggingface_hub import hf_hub_download
        return open(hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", rel, repo_type="dataset"))
    items = []
    for cat in CALL_CATS + ("irrelevance",):
        ans = {} if cat == "irrelevance" else {a["id"]: a["ground_truth"] for a in (json.loads(l) for l in rd(f"possible_answer/BFCL_v3_{cat}.json"))}
        for l in rd(f"BFCL_v3_{cat}.json"):
            r = json.loads(l)
            tools = [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""), "parameters": norm_schema(f.get("parameters") or {"type": "object", "properties": {}})}} for f in r["function"]]
            items.append(dict(messages=r["question"][0], tools=tools, gold=ans.get(r["id"]), meta=dict(cat=cat, id=r["id"])))
    return items


def parse_calls(text):
    """Calls from <tool_call>{"name", "arguments"}</tool_call> blocks: [] when there is none, None when a block is malformed."""
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    if not blocks: return [] if "<tool_call>" not in text else None
    out = []
    for b in blocks:
        try: o = json.loads(b)
        except Exception: return None
        if not isinstance(o, dict) or not isinstance(o.get("name"), str) or not isinstance(o.get("arguments"), dict): return None
        out.append(dict(name=o["name"], arguments=o["arguments"]))
    return out


def _std(x): return re.sub(r"[ \,\.\/\-\_\*\^]", "", x).lower().replace("'", '"')


def _match(v, a):
    if isinstance(a, bool) or isinstance(v, bool): return isinstance(v, bool) and isinstance(a, bool) and v == a
    if isinstance(a, str) and isinstance(v, str): return _std(v) == _std(a)
    if isinstance(a, (int, float)) and isinstance(v, (int, float)): return float(v) == float(a)
    if isinstance(a, (list, tuple)) and isinstance(v, (list, tuple)): return len(a) == len(v) and all(_match(x, y) for x, y in zip(v, a))
    if isinstance(a, dict) and isinstance(v, dict):
        for k, acc in a.items():
            acc = acc if isinstance(acc, list) else [acc]
            if k not in v:
                if "" not in acc: return False
            elif not any(_match(v[k], x) for x in acc if x != ""): return False
        return all(k in a for k in v)
    return v == a


def call_ok(call, gt):
    (name, params), = gt.items()
    if call["name"] != name: return False
    args = call["arguments"]
    if not isinstance(args, dict): return False                     # a native call whose arguments were not a JSON object
    for p, acc in params.items():
        if p not in args:
            if "" not in acc: return False                          # "" among the accepted values marks an optional parameter
        elif not any(_match(args[p], x) for x in acc if x != "") and not (args[p] == "" and "" in acc): return False
    return all(p in params for p in args)


def calls_ok(calls, gts):
    if calls is None or len(calls) != len(gts): return False
    left = list(calls)
    for gt in gts:
        k = next((i for i, c in enumerate(left) if call_ok(c, gt)), None)
        if k is None: return False
        left.pop(k)
    return True


def score(items, replies, tool_calls=None):
    """(metrics, marks, info). marks hold the call categories only (the interval of `bfcl` is over them); info["correct"] has every
    item, the irrelevance ones included."""
    ok, n, rec, every = {}, {}, [], []
    for i, (it, t) in enumerate(zip(items, replies)):
        calls = (tool_calls[i] if tool_calls and tool_calls[i] is not None else None)
        calls = calls if calls is not None else parse_calls(t)
        c = it["meta"]["cat"]; n[c] = n.get(c, 0) + 1
        good = (calls == []) if c == "irrelevance" else calls_ok(calls, it["gold"])
        ok[c] = ok.get(c, 0) + good; rec.append(bool(good) if c != "irrelevance" else None); every.append(bool(good))
    res = {f"bfcl_{c}": round(100 * ok.get(c, 0) / n[c], 2) for c in n}
    res["bfcl"] = round(sum(res[f"bfcl_{c}"] for c in CALL_CATS if f"bfcl_{c}" in res) / len(CALL_CATS), 2)
    return res, rec, dict(correct=every)
