#!/usr/bin/env python3
"""gen_lang.py WORLD_DATA_DIR OUT_DIR [SEED=20261222] - "lang_v1": real-world language understanding items built automatically from the
fresh world_v1 documents (all published after the training data of every model we compare), English and Chinese. No language model writes
or checks any item: every item is cut from a real document, and the correct option is the document's own text.

Five tasks (each item: a context, four options, the index of the real one):
  next_para    discourse: which paragraph really comes next? (the next paragraph / two later paragraphs of the same document / one
               paragraph of the most similar other document, similar length)
  sent_order   coherence: the paragraph in its original order, or with one pair of neighbouring sentences swapped (three such options;
               same characters in every option)
  consistency  reading: a later sentence that repeats a number stated earlier in the document, against the same sentence with that
               number replaced by other numbers of the same length that also occur earlier (names were tried and dropped: too noisy)
  qa_match     question answering: which of four answers was written for this question (StackExchange; the other three were written
               for the three most similar questions of the same site, by word overlap)
  title_match  gist: which title belongs to this text (other three: titles of the three most similar documents of the same kind)
v1 check (12-22, Note 0.5B, 60 items per task): random distractors were too easy (titles 95 %, answers 88 %), so distractors are now the
most similar documents and the order task swaps only neighbouring sentences.
Record: id, task, lang, domain, doc_id, context, options, gold, same_chars (True when all options contain the same characters)."""
import json, glob, os, re, random, sys, collections
SRC, OUT = sys.argv[1], sys.argv[2]; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20261222
os.makedirs(OUT, exist_ok=True)
docs = []
for p in sorted(glob.glob(os.path.join(SRC, "*.jsonl"))):
    for l in open(p, encoding="utf-8"):
        d = json.loads(l)
        if d["domain"] in ("code", "discussion", "en_wiki_old"): continue          # code: not language; HN threads: no paragraph structure
        docs.append(d)
B = lambda s: len(s.encode("utf-8"))
ZH = lambda s: len(re.findall(r"[\u4e00-\u9fff]", s)) > 0.3 * max(1, len(s))
def prose(p):
    p = p.strip()
    if not 120 <= B(p) <= 1600 or p.startswith(("==", "\\", "-", "*", "|", "http", "[", ">", "#", "$")): return False
    if len(re.findall(r"[\\{}$^_|=<>]", p)) > 0.01 * len(p) or p.count("http") > 1: return False
    return bool(re.search(r"[.!?。！？]", p))
def norm_para(p, dom):                                                   # hard-wrapped lines (arXiv LaTeX, Federal Register) become one line
    return p.strip() if dom.startswith("se_") else re.sub(r"\s*\n\s*", " ", p.strip())
STOP = set("""The This That These Those There Their They Then When Where What Which While With Without Within After Before Because Since
Although Though However Moreover Furthermore Therefore Thus Hence Here Each Every Some Many Most Other Such Both Either Neither Our Its His Her
Figure Table Section Equation Appendix Results Methods Discussion Conclusion Introduction Abstract Note Notes Example Theorem Lemma Proof
Definition Remark Corollary Proposition Assumption Step First Second Third Finally Also Only Even Just Below Above Parameter Data Model
January February March April May June July August September October November December Monday Tuesday Wednesday Thursday Friday Saturday Sunday""".split())
def names_in(t):                                       # proper names: capitalised words that also occur in mid-sentence somewhere in t
    mid = set(re.findall(r"(?<=[a-z,;:] )([A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})*)\b", t))
    return {w for w in mid if w.split()[0] not in STOP}
def sents(p, zh):
    s = re.findall(r"[^。！？]+[。！？]", p) if zh else re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", p)
    return [x.strip() for x in s if x.strip()]
def doc_parts(d):
    t = d["text"]; lines = t.split("\n", 1); title = lines[0].strip(); body = lines[1] if len(lines) > 1 else ""
    if d["domain"].startswith("se_"):
        q, _, a = body.partition("\nAnswer:\n"); return title, [norm_para(x, d["domain"]) for x in q.split("\n\n") if x.strip()], a.strip()
    return title, [norm_para(x, d["domain"]) for x in body.split("\n\n") if x.strip()], ""
P = {}
for d in docs:
    title, paras, ans = doc_parts(d); P[d["id"]] = dict(d=d, title=title, paras=paras, ans=ans, zh=ZH(d["text"][:2000]))
WORD = re.compile(r"[a-z]{4,}|[\u4e00-\u9fff]{2}")
def bag(t): return set(WORD.findall(t.lower()))
for x in P.values(): x["bag"] = bag(x["title"] + " " + " ".join(x["paras"][:4]))
def similar(x, cands, k):                                # the k documents of the same kind whose words overlap most with x (hard distractors)
    sc = [(len(x["bag"] & P[j]["bag"]) / (1 + len(x["bag"] | P[j]["bag"])), j) for j in cands if j != x["d"]["id"] and P[j]["zh"] == x["zh"]]
    return [j for _, j in sorted(sc, reverse=True)[:k]]
by_dom = collections.defaultdict(list)
for i, x in P.items(): by_dom[x["d"]["domain"]].append(i)
def ctx_of(x, k, limit=2500):
    c = x["title"] + "\n\n" + "\n\n".join(x["paras"][:k]); return c[-limit:] if B(c) > limit else c
items = collections.defaultdict(list); R = random.Random(SEED)
def add(task, x, ctx, gold, wrong, same=False):
    opts = [gold] + wrong; R.shuffle(opts)
    if len(set(opts)) != 4: return
    items[task].append(dict(task=task, lang="zh" if x["zh"] else "en", domain=x["d"]["domain"], doc_id=x["d"]["id"], context=ctx, options=opts, gold=opts.index(gold), same_chars=same))
for i, x in sorted(P.items()):
    r = random.Random(f"{SEED}:{i}"); ps = x["paras"]; good = [k for k, p in enumerate(ps) if prose(p)]; dom = x["d"]["domain"]
    # next_para: target paragraph k (>= 2 paragraphs of context), one later paragraph of the same document, two from other documents
    cand = [k for k in good if k >= 2 and len([j for j in good if j >= k + 2]) >= 2]
    if cand:
        k = r.choice(cand); later = r.sample([j for j in good if j >= k + 2], 2); L = B(ps[k]); others = []
        for j in similar(x, by_dom[dom], 8):
            op = [p for p in P[j]["paras"] if prose(p) and 0.6 * L <= B(p) <= 1.6 * L]
            if op: others.append(r.choice(op)); break
        if others: add("next_para", x, ctx_of(x, k) + "\n\n", ps[k], [ps[j] for j in later] + others)
    # sent_order: a paragraph with 4-8 sentences, the original order against three other orders
    cand = [k for k in good if k >= 1 and 4 <= len(sents(ps[k], x["zh"])) <= 8]
    if cand:
        k = r.choice(cand); ss = sents(ps[k], x["zh"]); j = "" if x["zh"] else " "; orig = j.join(ss); perms = set()
        for a_ in r.sample(range(len(ss) - 1), len(ss) - 1):   # each wrong option swaps one pair of neighbouring sentences
            q = ss[:]; q[a_], q[a_ + 1] = q[a_ + 1], q[a_]; s2 = j.join(q)
            if s2 != orig: perms.add(s2)
            if len(perms) == 3: break
        if len(perms) == 3: add("sent_order", x, ctx_of(x, k, 1500) + "\n\n", orig, sorted(perms), True)
    # consistency: a sentence in paragraph k >= 2 repeats a value (number with 2+ digits, or a capitalised name) seen earlier
    ctxt = ""; done = False
    for k in good:
        if k < 2 or done: continue
        ctxt = ctx_of(x, k)
        for s in sents(ps[k], x["zh"]):
            if not 40 <= B(s) <= 400: continue
            nums = re.findall(r"(?<![\d.,])\d{2,}(?![\d.,])", s)
            names = []   # 12-22 check: capitalised-word swaps hit headings and common nouns ("Register", "Final", "Science"), so only numbers are swapped
            for v in nums + names:
                if s.startswith(v) or v not in ctxt: continue
                pool = set(re.findall(r"(?<![\d.,])\d{2,}(?![\d.,])", ctxt)) if v.isdigit() else names_in(ctxt)
                pool = sorted(w for w in pool if w != v and w not in s and (len(w) == len(v) if v.isdigit() else abs(len(w) - len(v)) <= 6))
                if len(pool) < 3: continue
                pre = ctxt + "\n\n" + ps[k][:ps[k].index(s)] if s in ps[k] else ctxt + "\n\n"
                wrong = [re.sub(r"(?<![\w.,])" + re.escape(v) + r"(?![\w.,])", w, s, count=1) for w in r.sample(pool, 3)]
                if all(w != s for w in wrong):
                    add("consistency", x, pre[-2500:], s, wrong); done = True; break
            if done: break
    # title_match: the first prose paragraphs against four titles of the same kind (not StackExchange titles: those are questions)
    if len(good) >= 1 and not dom.startswith("se_") and dom != "gov_legal" and 15 <= B(x["title"]) <= 200:   # Federal Register titles carry no content
        body = "\n\n".join(ps[k] for k in good[:3])[:1500]; ts = set()
        for j in similar(x, by_dom[dom], 12):
            o = P[j]
            if 15 <= B(o["title"]) <= 200 and o["title"] != x["title"]: ts.add(o["title"])
            if len(ts) == 3: break
        if len(ts) == 3: add("title_match", x, body + "\n\nTitle:", " " + x["title"], [" " + t for t in sorted(ts)])
    # qa_match: StackExchange question, its accepted / top answer against answers written for three other questions of the same site
    if dom.startswith("se_") and x["ans"] and 100 <= B(x["ans"]) and ps:
        site = x["d"]["id"].split(":")[1]; a0 = x["ans"][:900]; others = set()
        for j in similar(x, [j for j in by_dom[dom] if j.split(":")[1] == site], 10):
            o = P[j]
            if o["ans"] and B(o["ans"]) >= 100: others.add(o["ans"][:900])
            if len(others) == 3: break
        if len(others) == 3:
            q = (x["title"] + "\n\n" + "\n\n".join(ps))[:2000]; add("qa_match", x, q + "\n\nAnswer:\n", a0, sorted(others))
tot = 0; pos = [0] * 4
for t, rows in items.items():
    with open(os.path.join(OUT, t + ".jsonl"), "w", encoding="utf-8") as fo:
        for n, it in enumerate(rows):
            it["id"] = f"{t}-{n}"; fo.write(json.dumps(it, ensure_ascii=False) + "\n"); pos[it["gold"]] += 1; tot += 1
    print(t, len(rows), dict(collections.Counter(x["lang"] for x in rows)), "domains", len({x["domain"] for x in rows}))
print("items", tot, "gold positions", pos)
