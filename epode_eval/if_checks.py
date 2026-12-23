"""Constraint checking for IFBench and Multi-IF with the checker classes of their official repositories (only the checkers are used)."""
import csv, importlib.util, json, os, random, sys, types
from .scoring import issue


def variants(resp):
    """The loose variants of IFEval: the reply, without its first line, without its last line, without both; each also without '*'."""
    r = resp.split("\n"); base = [resp, "\n".join(r[1:]).strip(), "\n".join(r[:-1]).strip(), "\n".join(r[1:-1]).strip()]
    return base + [x.replace("*", "") for x in base]


def follows(registry, ids, kwargs, prompt, resp):
    """True if resp follows every instruction, False if it breaks one, None if a checker itself raised (recorded as scorer_error: a
    crash of the checker is not the model's mistake). An empty reply follows nothing. None-valued kwargs are dropped (the official
    loose function fails on them); instructions that take the prompt get it."""
    if not resp.strip(): return False
    broken = False
    for iid, kw in zip(ids, kwargs):
        try:
            inst = registry[iid](iid); kw = {k: v for k, v in (kw or {}).items() if v is not None}
            inst.build_description(**kw); a = inst.get_instruction_args()
            if a and "prompt" in a: inst.build_description(prompt=prompt)
            if not inst.check_following(resp): return False
        except Exception as e:
            issue("scorer_error", f"{iid}: {type(e).__name__}"); broken = True
    return None if broken else True


def load_multi_if(repo_dir, n_per_lang=150, seed=20261222):
    """(checker registry, rows) for a seeded sample of English and Chinese Multi-IF conversations. pythainlp (Thai) is stubbed."""
    if "pythainlp" not in sys.modules:
        m = types.ModuleType("pythainlp"); t = types.ModuleType("pythainlp.tokenize"); t.sent_tokenize = t.word_tokenize = lambda x, *a, **k: [x]; m.tokenize = t
        sys.modules["pythainlp"] = m; sys.modules["pythainlp.tokenize"] = t
    spec = importlib.util.spec_from_file_location("mif_ifeval", os.path.join(repo_dir, "ifeval.py")); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    from huggingface_hub import hf_hub_download
    csv.field_size_limit(10 ** 9); R = list(csv.DictReader(open(hf_hub_download("facebook/Multi-IF", "multiIF_20241018.csv", repo_type="dataset"), encoding="utf-8")))
    rnd = random.Random(seed); rows = []
    for lang, code in (("English", "en"), ("Chinese", "zh")):
        pool = [r for r in R if r["language"] == lang and all(r.get(f"turn_{t}_prompt") for t in (1, 2, 3))]
        for r in rnd.sample(pool, min(n_per_lang, len(pool))):
            turns = []
            for t in (1, 2, 3):
                kws = [json.loads(k) if isinstance(k, str) else k for k in json.loads(r[f"turn_{t}_kwargs"])]
                turns.append(dict(user=json.loads(r[f"turn_{t}_prompt"])["content"], ids=json.loads(r[f"turn_{t}_instruction_id_list"]), kwargs=kws))
            rows.append(dict(lang=code, turns=turns))
    return M.INSTRUCTION_DICT, rows
