#!/usr/bin/env python3
"""verify_ueval.py UEVAL_JSONL [REPORT_JSON]  -- independent checks of every UEval item (2026-12-05).

1. Gold recomputation from the structured world in 'meta', with code written separately from the generator's own bookkeeping:
     entity  replay the transfers / swaps from the initial holdings
     logic   model check: enumerate every truth assignment of (P, A, B) that satisfies the stated facts; the asked variable must have
             the same value in all of them (exactly one answer entailed) and the facts must be satisfiable
     order   the stated (earlier, later) pairs must force a unique total order (Kahn: one source at every step), the order must be the
             true one, and each pair must be stated in one sentence of the context
     dialog  replay the booking changes
     persona the asked fact's current value; every competing value must occur in the context and differ from it
     cohere  re-split the fresh source document: gold = the sentence after the context, distractors differ from it
     natural re-split the source: gold = the true sentence; distractors = the same tokens in another order (L3/L4: exactly 2 moved)
     math    replay the operations
     code    execute the program again
2. Format: unique ids, unique (context, choices), distinct choices, gold index in range, gold choice text consistent with the answer.
3. Shortcut diagnostics per cell (family, lang, level): gold position spread, and the accuracy of three answer-blind heuristics
   (longest choice, shortest choice, largest word / character-bigram overlap with the context). A heuristic far above chance in a
   cell means that cell can be solved without understanding; it is reported, and the full-set build must keep these near chance
   except where the shortcut IS the skill (L1 copy levels are allowed to be easy).
Exit code 1 if any item fails a check."""
import collections, contextlib, io, itertools, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_ueval as G   # only for the fixed vocab tables and the sentence splitter of the fresh documents

rows = [json.loads(l) for l in open(sys.argv[1])]
fails = collections.defaultdict(list)
def bad(r, why): fails[r["family"]].append((r["id"], why))

# ------------------------------------------------------------------ format
ids = collections.Counter(r["id"] for r in rows)
keys = collections.Counter((r["context"], tuple(r["choices"])) for r in rows)
for r in rows:
    if ids[r["id"]] > 1: bad(r, "duplicate id")
    if keys[(r["context"], tuple(r["choices"]))] > 1: bad(r, "duplicate item")
    if len(set(r["choices"])) != len(r["choices"]): bad(r, "repeated choice")
    if not (0 <= r["gold"] < len(r["choices"])): bad(r, "gold out of range")
    if len(r["choices"]) < 2: bad(r, "fewer than 2 choices")

fresh = {l: dict(G.load_fresh(l)) for l in ("en", "zh")}
EN_YES = {" Yes": True, " No": False}; ZH_YES = {"是": True, "否": False}


def run(src):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {"__builtins__": {"print": print, "range": range, "len": len, "sum": sum, "max": max, "min": min, "sorted": sorted,
                                    "abs": abs, "list": list, "str": str, "int": int, "enumerate": enumerate}})
    return buf.getvalue().strip()


def expand(rows):
    """the items plus every demo in their prefix (v1.1), each checked like an item; the prefix must be exactly the demos, and no demo may
    be a test item of the same cell."""
    out = []; own = collections.defaultdict(set)
    for r in rows: own[(r["family"], r["lang"], r["level"])].add(r["context"][r["meta"].get("prefix_len", 0):])
    for r in rows:
        out.append(r); m = r["meta"]
        if m.get("demos"):
            pre = "".join(d["context"] + d["choices"][d["gold"]] + "\n\n" for d in m["demos"])
            if len(pre) != m["prefix_len"] or r["context"][:m["prefix_len"]] != pre: bad(r, "demo prefix does not match the demos")
            for i, d in enumerate(m["demos"]):
                if d["context"] in own[(r["family"], r["lang"], r["level"])]: bad(r, "a demo is a test item")
                out.append(dict(d, id=f"{r['id']}/demo{i}", family=r["family"], lang=r["lang"], level=r["level"]))
    return out


for r in expand(rows):
    f, m, E = r["family"], r["meta"], r["lang"] == "en"
    gold = r["choices"][r["gold"]]
    CTX = r["context"][m.get("prefix_len", 0):]
    try:
        if f == "entity":
            hold = {n: c for n, c in zip(m["names"], m["init"])}
            for kind, a, b in m["moves"]:
                hold[a], hold[b] = hold[b], hold[a]          # a give with hand-back and a swap both exchange the two items
            owner = [n for n, c in hold.items() if c == m["query_color"]]
            if owner != [m["answer"]]: bad(r, f"replay owner {owner} != {m['answer']}")
            if gold.strip() != m["answer"]: bad(r, "gold choice is not the owner")
            if any(c.strip() not in m["names"] for c in r["choices"]): bad(r, "choice is not a person in the story")
        elif f == "logic":
            models = []
            for vals in itertools.product((False, True), repeat=3):
                w = dict(zip("PAB", vals)); ok = True
                for c in m["cons"]:
                    if c[0] == "is" and w[c[1][0]] != c[1][1]: ok = False
                    if c[0] == "imp" and w[c[1][0]] == c[1][1] and w[c[2][0]] != c[2][1]: ok = False
                if ok: models.append(w)
            if not models: bad(r, "facts unsatisfiable")
            ent = {w[m["query"]] for w in models}
            if len(ent) != 1: bad(r, f"answer not entailed ({len(models)} models)")
            elif ent.pop() != m["answer"]: bad(r, "entailed answer != stored answer")
            if (EN_YES if E else ZH_YES).get(gold) != m["answer"]: bad(r, "gold choice != answer")
        elif f == "order":
            n = len(m["events"]); pairs = [tuple(p) for p in m["pairs"]]
            if any(i >= j for i, j in pairs): bad(r, "pair against the true order")
            indeg = {k: 0 for k in range(n)}; out = collections.defaultdict(list)
            for i, j in pairs: indeg[j] += 1; out[i].append(j)
            topo = []
            while len(topo) < n:
                src = [k for k in range(n) if indeg[k] == 0 and k not in topo]
                if len(src) != 1: bad(r, f"order not unique ({len(src)} sources)"); break
                topo.append(src[0])
                for j in out[src[0]]: indeg[j] -= 1
            if topo == list(range(n)) and gold != m["events"][m["qpos"]]: bad(r, "gold != event at asked position")
            sents = re.split(r"(?<=[.。])\s*", CTX.split("\n")[0])
            key = (lambda e: e.split()[-1]) if E else (lambda e: e)
            for i, j in pairs:
                if not any(key(m["events"][i]) in s and key(m["events"][j]) in s for s in sents): bad(r, f"pair {i},{j} not stated")
            if len(sents) - 1 - (1 if sents[-1] == "" else 0) != len(pairs): bad(r, "relation sentence count != pairs")
        elif f == "dialog":
            cur = {k: dict(v) for k, v in m["init"].items()}
            for who, field, v in m["changes"]: cur[who][field] = v
            if cur[m["who"]][m["ask"]] != m["value"]: bad(r, "replayed value != stored value")
            render = {"day": (G.DAYS_EN if E else G.DAYS_ZH), "time": (G.TIMES if E else G.TIMES_ZH)}
            txt = (lambda v: render[m["ask"]][v]) if m["ask"] in render else (lambda v: str(v))
            if txt(m["value"]) not in gold: bad(r, "gold reply does not state the current value")
            for i, c in enumerate(r["choices"]):
                if i != r["gold"] and txt(m["value"]) in c and m["ask"] != "size": bad(r, "distractor states the current value")
        elif f == "persona":
            PD = (G.PERSONA_EN if E else G.PERSONA_ZH)[m["fact"]]
            if gold != (" " if E else "") + PD["a"].format(v=m["value"]): bad(r, "gold reply != current value")
            ctx = CTX
            for k in ("b", "third", "old"):
                if m[k] is not None:
                    if m[k] == m["value"]: bad(r, f"{k} value equals the answer")
                    if m[k] not in ctx: bad(r, f"{k} value not in the dialogue")
            cur = PD["change"].format(o=m["old"], v=m["value"]) if m["old"] else PD["self"].format(v=m["value"])
            if cur not in ctx: bad(r, "A never states the current value")
            for i, c in enumerate(r["choices"]):
                if i != r["gold"] and c == gold: bad(r, "distractor equals gold")
        elif f in ("cohere", "natural"):
            ss = fresh[r["lang"]].get(m["doc"])
            if ss is None: bad(r, "source document missing"); continue
            sep = " " if E else ""
            if gold != sep + ss[m["pos"]]: bad(r, "gold is not the true sentence")
            if f == "cohere":
                nctx = 3 if r["level"] in (1, 3) else 1
                if CTX != sep.join(ss[m["pos"] - nctx:m["pos"]]): bad(r, "context is not the preceding sentences")
                doc_text = " ".join(ss); dchoices = [c for i, c in enumerate(r["choices"]) if i != r["gold"]]
                for d in m["distractors"]:
                    if d["doc"] == m["doc"]: bad(r, "distractor from the gold document")
                    if not d["terms"] or any(t in doc_text for t in d["terms"]): bad(r, "distractor title term occurs in the gold document")
                    if not any(t in c for c in dchoices for t in d["terms"]): bad(r, "distractor does not name its own subject")
                    dss = fresh[r["lang"]].get(d["doc"], [])
                    if not any(sep + x in dchoices for x in dss): bad(r, "distractor sentence not found in its document")
            else:
                if CTX != ss[m["pos"] - 1]: bad(r, "context is not the preceding sentence")
                tok = (lambda s: s.strip().split(" ")) if E else (lambda s: list(s))
                g = tok(gold)
                for i, c in enumerate(r["choices"]):
                    if i == r["gold"]: continue
                    d = tok(c)
                    if sorted(d) != sorted(g): bad(r, "distractor is not a reordering")
                    moved = sum(1 for x, y in zip(d, g) if x != y)
                    if r["level"] >= 3 and moved != 2: bad(r, f"L{r['level']} distractor moves {moved} tokens")
                    if r["level"] >= 3:
                        at = [k for k, (x, y) in enumerate(zip(d, g)) if x != y]
                        if len(at) == 2 and at[1] - at[0] != (2 if r["level"] == 3 else 1): bad(r, "swap distance wrong")
        elif f == "math":
            v = m["start"]
            for op, x in m["steps"]:
                if op == "add": v += x
                elif op == "add2": v += x[0] * x[1]
                elif op == "sub": v -= x
                elif op == "mul": v *= x
                elif op == "div":
                    if v % x: bad(r, "non-integer division")
                    v //= x
            if v != m["answer"] or int(gold) != v: bad(r, f"replayed {v} != {m['answer']} / gold {gold}")
            if any(int(c) == v for i, c in enumerate(r["choices"]) if i != r["gold"]): bad(r, "distractor equals answer")
            if any(int(c) <= 0 for c in r["choices"]): bad(r, "non-positive choice")
            nums = [m["start"]] + [y for _, x in m["steps"] for y in (x if isinstance(x, list) else [x])]
            if any(str(y) not in CTX for y in nums): bad(r, "a number of the story is missing from the text")
        elif f == "code":
            out = run(m["src"])
            if out != m["answer"] or gold.strip() != out: bad(r, "re-executed output != gold")
            if m["src"] not in CTX: bad(r, "program not in context")
            if any(c.strip() == out for i, c in enumerate(r["choices"]) if i != r["gold"]): bad(r, "distractor equals output")
    except Exception as e:
        bad(r, f"exception {type(e).__name__}: {e}")

# ------------------------------------------------------------------ shortcut diagnostics
def feats(s, E):
    return set(re.findall(r"[A-Za-z0-9]+", s.lower())) if E else {s[i:i + 2] for i in range(len(s) - 1)}

cells = collections.defaultdict(list)
for r in rows: cells[(r["family"], r["lang"], r["level"])].append(r)
diag = {}
for k, rs in sorted(cells.items()):
    E = k[1] == "en"; n = len(rs)
    chance = sum(1 / len(r["choices"]) for r in rs) / n
    def acc(pick): return sum(pick(r) == r["gold"] for r in rs) / n
    longest = acc(lambda r: max(range(len(r["choices"])), key=lambda i: (len(r["choices"][i]), -i)))
    shortest = acc(lambda r: min(range(len(r["choices"])), key=lambda i: (len(r["choices"][i]), i)))
    overlap = acc(lambda r: max(range(len(r["choices"])), key=lambda i: (len(feats(r["choices"][i], E) & feats(r["context"], E)), -i)))
    pos = collections.Counter(r["gold"] for r in rs)
    diag["/".join(map(str, k))] = dict(n=n, chance=round(chance, 3), longest=round(longest, 3), shortest=round(shortest, 3),
                                       overlap=round(overlap, 3), gold_pos=dict(sorted(pos.items())),
                                       flag=max(longest, shortest, overlap) - chance > 0.25)

nfail = sum(len(v) for v in fails.values())
print(f"items {len(rows)}  failed {nfail}")
for fam, v in fails.items():
    print(f"  {fam}: {len(v)} failures, e.g. {v[:3]}")
print("cell                 n  chance longest shortest overlap  gold positions        flag")
for k, d in diag.items():
    print(f"{k:18s} {d['n']:4d}  {d['chance']:.2f}   {d['longest']:.2f}    {d['shortest']:.2f}    {d['overlap']:.2f}   "
          f"{str(d['gold_pos']):22s} {'<<' if d['flag'] else ''}")
if len(sys.argv) > 2:
    json.dump(dict(items=len(rows), failed=nfail, failures={k: v for k, v in fails.items()}, diagnostics=diag),
              open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
sys.exit(1 if nfail else 0)
