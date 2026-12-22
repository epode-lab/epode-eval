#!/usr/bin/env python3
"""make_pairs.py DATA_DIR OUT_DIR [--prefix 2000] [--per-doc 2] [--cap 4000] [--seed 0]  (RealBench v1, 2026-12-22)

Minimal-pair items from fresh real documents (world_v1: every document newer than every model's training data). Each item is
  prefix  real text before the change (at most --prefix bytes, cut at a whitespace or line boundary)
  good    the real continuation: from the start of the sentence / line with the change to its end plus a short real tail
  bad     the same continuation with ONE controlled change
A model passes an item when it gives prefix+good a higher probability than prefix+bad (whole strings, each model with its own
tokenizer, so the comparison does not depend on the tokenizer). No question, no options, no answer format.

Item types (field "type"):
  lang.entity     a later mention of a number / name that already occurred, swapped for another same-shape one of the same document
  lang.connect    a discourse connective swapped for one with the opposite relation (However <-> Therefore, 但是 <-> 因此, ...)
  lang.order      two adjacent sentences swapped (same bytes, different order)
  lang.agree      English agreement / article corrupted in a real sentence (is <-> are, has <-> have, a <-> an, ...)
  math.arith      an integer result of a + b, a - b, a * b printed in the text, changed to a near wrong number (checked wrong)
  math.sign       a + / - inside a later formula flipped
  math.var        a single-letter variable in a later formula replaced by another variable letter of the same document
  code.mutate     one behaviour-changing operator mutation in a later code line (== / !=, < / <=, && / ||, true / false, +1 / -1, ...)
  code.ident      a later use of an identifier replaced by another identifier of the same file with the same naming style
Python files are compiled after a code change and the item is dropped when the mutated file no longer parses.
Changes only happen after the first 600 bytes of a document, so there is real context before every change."""
import argparse, glob, json, os, random, re, unicodedata

TEXT_DOMAINS_SKIP_ORDER = {"code"}
EN_CONNECT = [("However, ", "Therefore, "), ("Therefore, ", "However, "), ("Thus, ", "However, "), ("Moreover, ", "However, "),
              ("Consequently, ", "Nevertheless, "), ("Nevertheless, ", "Consequently, "), ("In contrast, ", "Similarly, "),
              ("Similarly, ", "In contrast, "), ("As a result, ", "Despite this, "), ("Despite this, ", "As a result, "),
              (" because ", " although "), (" although ", " because "), (" but ", " so "), (" so that ", " even though ")]
ZH_CONNECT = [("但是", "因此"), ("因此", "但是"), ("然而", "所以"), ("所以", "然而"), ("因为", "虽然"), ("虽然", "因为"),
              ("此外", "然而"), ("不过", "因此"), ("于是", "但是"), ("由于", "尽管"), ("尽管", "由于")]
EN_AGREE = [(" is ", " are "), (" are ", " is "), (" was ", " were "), (" were ", " was "), (" has ", " have "), (" have ", " has "),
            (" does ", " do "), (" doesn't ", " don't "), (" don't ", " doesn't ")]
CODE_MUT = [("==", "!="), ("!=", "=="), ("<=", "<"), (">=", ">"), (" < ", " <= "), (" > ", " >= "), ("&&", "||"), ("||", "&&"),
            (" and ", " or "), (" or ", " and "), ("True", "False"), ("False", "True"), ("true", "false"), ("false", "true"),
            ("+ 1", "- 1"), ("- 1", "+ 1"), ("+= 1", "-= 1"), ("-= 1", "+= 1"), ("++", "--"), ("--", "++"), ("min(", "max("),
            ("max(", "min("), (" + ", " - "), (" - ", " + ")]
KEYWORDS = set("""and as assert async await break case catch char class const continue def default del do double elif else enum except
export extends false final finally float for from func function go if impl import in int interface is lambda let long match mod mut new
nil none null or package pass private protected pub public raise return self static struct super switch this throw true try type typeof
use var void while with yield string bool fn str len print range list dict set map int64 int32 uint8 size_t auto""".split())
NUM = re.compile(r"(?<![\w.,])(\d{2,7}(?:\.\d+)?)(?![\w.,]|\.\d)")
NAME = re.compile(r"(?<![\w-])([A-Z][a-z]{3,}(?: [A-Z][a-z]{3,})?)(?![\w-])")
ARITH = re.compile(r"(?<![\w.])(\d{1,5})\s*(\+|-|\*|\\times|\\cdot|×)\s*(\d{1,5})\s*=\s*(\d{1,10})(?![\w.])")
FORMULA = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\$([^$\n]{6,200})\$|\\begin\{(?:equation|align)\*?\}(.+?)\\end\{(?:equation|align)\*?\}", re.S)
IDENT = re.compile(r"(?<![\w.$])([A-Za-z_][A-Za-z0-9_]{3,30})(?![\w])")


def cut_prefix(text, end, nbytes):
    """Real text before byte-ish position end (character index), at most nbytes UTF-8 bytes, starting at a whitespace boundary."""
    s = text[:end]; b = s.encode()
    if len(b) <= nbytes: return s
    t = b[-nbytes:].decode("utf-8", "ignore"); m = re.search(r"\s", t)
    return t[m.end():] if m and m.end() < 200 else t


def sent_bounds(text, pos, zh):
    """Start and end (character indexes) of the sentence / line around pos."""
    pat = r"[。！？\n]" if zh else r"(?<=[.!?])\s+|\n"
    st = 0
    for m in re.finditer(pat, text[:pos]): st = m.end()
    m = re.search(pat, text[pos:]); en = pos + (m.end() if m else len(text) - pos)
    return st, en


def tail(text, en, nbytes=160):
    t = text[en:en + nbytes * 2].encode()[:nbytes].decode("utf-8", "ignore")
    m = re.search(r"\s\S*$", t); return t[:m.start()] if m and m.start() > 40 else t


def item(doc, typ, text, a, b, new, args, zh, meta, line_mode=False):
    """Item changing text[a:b] into new; the continuation covers the sentence (line for code) around the change plus a real tail."""
    if line_mode:
        st = text.rfind("\n", 0, a) + 1; en = text.find("\n", b); en = len(text) if en < 0 else en + 1
        nxt = en
        for _ in range(4):
            j = text.find("\n", nxt); nxt = len(text) if j < 0 else j + 1
        good = text[st:nxt]; bad = text[st:a] + new + text[b:nxt]
    else:
        st, en = sent_bounds(text, a, zh); tl = tail(text, max(en, b))
        good = text[st:max(en, b)] + tl; bad = text[st:a] + new + text[b:max(en, b)] + tl
    if st < 300 or good == bad or len(good.encode()) > 1200: return None
    return dict(id=f"{doc['id']}#{typ}#{a}", domain=doc["domain"], type=typ, created=doc.get("created"),
                prefix=cut_prefix(text, st, args.prefix), good=good, bad=bad, meta=meta)


def is_zh(doc): return doc["domain"].startswith("zh") or sum(unicodedata.east_asian_width(c) == "W" for c in doc["text"][:2000]) > 300


def gen_entity(doc, text, rng, args, zh):
    out = []
    for kind, pat in (("num", NUM), ("name", NAME)):
        if kind == "name" and zh: continue
        occ = {}
        for m in pat.finditer(text): occ.setdefault(m.group(1), []).append(m.start(1))
        if kind == "name":                                                       # proper nouns only: never lower-case in this text,
            low = set(re.findall(r"[a-z]+", text))                               # and every occurrence inside a sentence
            occ = {v: ps for v, ps in occ.items() if v.split()[0].lower() not in low and v.split()[-1].lower() not in low
                   and all(re.search(r"[A-Za-z0-9,;:(]\s*$", text[max(0, q - 3):q]) for q in ps)}
        vals = [v for v in occ if len(occ[v]) >= 2 and occ[v][-1] > 600]; rng.shuffle(vals)
        for v in vals[:args.per_doc]:
            pos = [p for p in occ[v][1:] if p > 600]; p = rng.choice(pos)
            shape = (len(v), v.count("."), v.count(" ")) if kind == "num" else (v.count(" "),)
            alts = [w for w in occ if w != v and min(occ[w]) < p and
                    ((len(w), w.count("."), w.count(" ")) if kind == "num" else (w.count(" "),)) == shape and
                    abs(len(w) - len(v)) <= 2 and not (kind == "num" and (v[:2] in ("19", "20") and len(v) == 4) != (w[:2] in ("19", "20") and len(w) == 4))]
            if not alts: continue
            w = rng.choice(alts); it = item(doc, "lang.entity", text, p, p + len(v), w, args, zh, dict(kind=kind, orig=v, new=w))
            if it: out.append(it)
    return out


CJK = re.compile(r"[\u4e00-\u9fff]{2,4}")


def zh_terms(text):
    """Repeated 2-4 character CJK strings of a document, maximal ones only (not inside a longer one with the same count)."""
    c = {}
    for n in (2, 3, 4):
        for i in range(len(text) - n + 1):
            g = text[i:i + n]
            if all("\u4e00" <= ch <= "\u9fff" for ch in g): c[g] = c.get(g, 0) + 1
    return {g: k for g, k in c.items() if k >= 2 and not any(len(h) > len(g) and g in h and c[h] == k for h in c if len(h) == len(g) + 1)}


def gen_zh_terms(doc, text, rng, args, df):
    """Later mention of a rare repeated term (DF <= 2 over all Chinese documents: names, places, technical terms) swapped for
    another rare term of the same length that already occurred."""
    terms = [g for g, k in zh_terms(text).items() if df.get(g, 0) <= 2]
    pos = {g: [m.start() for m in re.finditer(re.escape(g), text)] for g in terms}
    vals = [g for g in terms if pos[g] and pos[g][-1] > 600]; rng.shuffle(vals); out = []
    for v in vals:
        if len(out) >= args.per_doc: break
        p = rng.choice([q for q in pos[v][1:] if q > 600] or [pos[v][-1]])
        alts = [w for w in terms if w != v and len(w) == len(v) and pos[w] and pos[w][0] < p and v not in w and w not in v]
        if not alts: continue
        w = rng.choice(alts); it = item(doc, "lang.entity", text, p, p + len(v), w, args, True, dict(kind="zh_term", orig=v, new=w))
        if it: out.append(it)
    return out


def gen_replace_list(doc, text, rng, args, zh, pairs, typ, min_pos=600, line_mode=False, check=None):
    cands = []
    for old, new in pairs:
        i = text.find(old, min_pos)
        while i >= 0 and len(cands) < 400:
            cands.append((i, old, new)); i = text.find(old, i + len(old))
    rng.shuffle(cands); out = []
    for i, old, new in cands:
        if len(out) >= args.per_doc: break
        if typ == "lang.agree" and not re.match(r"[a-z]", text[i + len(old):i + len(old) + 1] or "x"): continue
        if line_mode:
            ls = text.rfind("\n", 0, i) + 1; line = text[ls:text.find("\n", i) if text.find("\n", i) >= 0 else len(text)]
            s = line.lstrip()
            if s.startswith(("//", "#", "*", "/*", "--", "<!--")) or line[:i - ls].count('"') % 2 or line[:i - ls].count("'") % 2: continue
            if old in ("++", "--") and not re.search(r"[\w\])]\s*$|^\s*[\w(]", line[:i - ls] + "|" + line[i - ls + 2:]): continue
        if check and not check(text[:i] + new + text[i + len(old):]): continue
        it = item(doc, typ, text, i, i + len(old), new, args, zh, dict(orig=old, new=new), line_mode)
        if it: out.append(it)
    return out


def gen_order(doc, text, rng, args, zh):
    pat = r"(?<=[。！？])" if zh else r"(?<=[.!?])\s+(?=[A-Z])"
    out = []
    for para in rng.sample(range(text.count("\n\n") + 1), min(6, text.count("\n\n") + 1)):
        if len(out) >= args.per_doc: break
        parts = text.split("\n\n"); off = sum(len(p) + 2 for p in parts[:para]); P = parts[para]
        if off < 600: continue
        sents = [s for s in re.split(pat, P) if s.strip()]
        if len(sents) < 3: continue
        k = rng.randrange(1, len(sents) - 1); s1, s2 = sents[k], sents[k + 1]
        if not (40 <= len(s1) <= 400 and 40 <= len(s2) <= 400) or s1.strip() == s2.strip(): continue
        a = off + P.find(s1); joiner = "" if zh else " "
        if P.find(s1 + joiner + s2) < 0: continue
        good_mid = s1 + joiner + s2; bad_mid = s2.strip() + joiner + s1.strip()
        st = a; en = a + len(good_mid); tl = tail(text, en)
        it = dict(id=f"{doc['id']}#lang.order#{a}", domain=doc["domain"], type="lang.order", created=doc.get("created"),
                  prefix=cut_prefix(text, st, args.prefix), good=good_mid + tl, bad=bad_mid + tl, meta={})
        if len(it["good"]) == len(it["bad"]) or abs(len(it["good"]) - len(it["bad"])) <= 2: out.append(it)
    return out


def gen_arith(doc, text, rng, args, zh):
    out = []
    for m in ARITH.finditer(text):
        if m.start() < 600 or len(out) >= args.per_doc: continue
        a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
        val = a + b if op == "+" else a - b if op == "-" else a * b
        if str(val) != c or val < 10: continue
        cand = {val + 1, val - 1, val + 10, val - 10, val * 10, int(c[::-1]) if c[::-1][0] != "0" else val + 2}
        cand = [x for x in cand if x > 0 and x != val and len(str(x)) == len(c)]
        if not cand: continue
        w = str(rng.choice(sorted(cand))); it = item(doc, "math.arith", text, m.start(4), m.end(4), w, args, zh, dict(expr=m.group(0), new=w))
        if it: out.append(it)
    return out


def gen_formula(doc, text, rng, args, zh):
    out = []; fs = [(m.start(), m.end(), m.group(0)) for m in FORMULA.finditer(text) if m.start() > 600]
    letters = set(re.findall(r"(?<![\\A-Za-z])([a-zA-Z])(?![A-Za-z])", " ".join(f for _, _, f in fs)))
    rng.shuffle(fs)
    for s, e, f in fs:
        if len(out) >= 3 * args.per_doc: break
        signs = [i for i, ch in enumerate(f) if ch in "+-" and 0 < i < len(f) - 1 and f[i - 1] not in "^_{(" and f[i + 1] not in "}"]
        if signs and rng.random() < 0.5:
            i = rng.choice(signs); new = "-" if f[i] == "+" else "+"
            it = item(doc, "math.sign", text, s + i, s + i + 1, new, args, zh, dict(formula=f[:120]))
            if it: out.append(it); continue
        digs = [mm for mm in re.finditer(r"(?<![\d.\\{])([2-9])(?![\d.])", f) if not re.search(r"\\(?:begin|end|label|ref|cite)\{[^}]*$", f[:mm.start()])]
        if digs and rng.random() < 0.5:                                          # math.coef: a coefficient / exponent digit 2-9 changed
            mm = rng.choice(digs); d0 = int(mm.group(1)); new = str(rng.choice([x for x in (d0 - 1, d0 + 1) if 2 <= x <= 9] or [d0 + 1]))
            it = item(doc, "math.coef", text, s + mm.start(1), s + mm.end(1), new, args, zh, dict(formula=f[:120], orig=mm.group(1), new=new))
            if it: out.append(it); continue
        vs = [mm for mm in re.finditer(r"(?<![\\A-Za-z])([a-zA-Z])(?![A-Za-z])", f)]
        if vs and len(letters) >= 3:
            mm = rng.choice(vs); alts = sorted(l for l in letters if l != mm.group(1) and l.islower() == mm.group(1).islower())
            if alts:
                w = rng.choice(alts); it = item(doc, "math.var", text, s + mm.start(1), s + mm.end(1), w, args, zh, dict(formula=f[:120], orig=mm.group(1), new=w))
                if it: out.append(it)
    return out


def py_ok(src):
    try: compile(src, "<f>", "exec"); return True
    except Exception: return False


TOK_MUT = {"==": "!=", "!=": "==", "<=": "<", ">=": ">", "<": "<=", ">": ">=", "&&": "||", "||": "&&", "+": "-", "-": "+",
           "++": "--", "--": "++", "+=": "-=", "-=": "+=", "and": "or", "or": "and", "True": "False", "False": "True",
           "true": "false", "false": "true", "min": "max", "max": "min"}


def gen_code_lex(doc, text, rng, args, chk):
    """code.mutate / code.ident from the language's own lexer (pygments): only real operator, constant and name tokens, never
    inside strings or comments."""
    from pygments.lexers import get_lexer_for_filename
    from pygments.token import Name, Operator, Keyword
    ext = doc["url"].rsplit(".", 1)[-1]
    try: lx = get_lexer_for_filename("f." + ext, stripnl=False, ensurenl=False)
    except Exception: return None
    toks = [(i, t, v) for i, t, v in lx.get_tokens_unprocessed(text)]
    mut, names = [], {}
    for k, (i, t, v) in enumerate(toks):
        if i < 1200: 
            if t in Name and t not in Name.Builtin and v.lower() not in KEYWORDS and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{3,30}", v): names.setdefault(v, []).append(i)
            continue
        if v in TOK_MUT and (t in Operator or t in Keyword or (t in Name.Builtin and v in ("min", "max"))):
            if v in ("<", ">", "+", "-") and not (text[i - 1:i] == " " and text[i + len(v):i + len(v) + 1] == " "): continue   # comparisons and binary +/- only
            mut.append((i, v))
        if t in Name and t not in Name.Builtin and v.lower() not in KEYWORDS and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{3,30}", v): names.setdefault(v, []).append(i)
    out = []; rng.shuffle(mut); cpd = 2 * args.per_doc                       # code files are long (about 15 KB): twice the items per file
    for i, v in mut:
        if len(out) >= cpd: break
        new = TOK_MUT[v]; nt = text[:i] + new + text[i + len(v):]
        if chk and not chk(nt): continue
        it = item(doc, "code.mutate", text, i, i + len(v), new, args, False, dict(orig=v, new=new, lang=ext), line_mode=True)
        if it: out.append(it)
    style = lambda w: ("_" in w, w[0].isupper(), w.isupper(), any(c.isupper() for c in w[1:]))
    vals = [w for w in names if len(names[w]) >= 2 and names[w][-1] > 1200]; rng.shuffle(vals); n = 0
    for v in vals:
        if n >= cpd: break
        p = rng.choice([q for q in names[v][1:] if q > 1200])
        alts = [w for w in names if w != v and len(names[w]) >= 2 and names[w][0] < p and style(w) == style(v) and abs(len(w) - len(v)) <= 4]
        if not alts: continue
        w = rng.choice(alts); nt = text[:p] + w + text[p + len(v):]
        if chk and not chk(nt): continue
        it = item(doc, "code.ident", text, p, p + len(v), w, args, False, dict(orig=v, new=w, lang=ext), line_mode=True)
        if it: out.append(it); n += 1
    return out


def gen_code(doc, text, rng, args):
    py = doc.get("sub", "").lower() in ("python", "py") or doc["id"].endswith(".py") or "def " in text[:3000] and "import " in text[:3000]
    chk = (lambda s: py_ok(s)) if py and py_ok(text) else None
    lex = gen_code_lex(doc, text, rng, args, chk)
    if lex is not None: return lex
    out = gen_replace_list(doc, text, rng, args, False, CODE_MUT, "code.mutate", min_pos=1200, line_mode=True, check=chk)
    occ = {}
    for m in IDENT.finditer(text): occ.setdefault(m.group(1), []).append(m.start(1))
    style = lambda w: ("_" in w, w[0].isupper(), w.isupper(), any(c.isupper() for c in w[1:]))
    names = [w for w in occ if w.lower() not in KEYWORDS and len(occ[w]) >= 2 and occ[w][-1] > 1200]; rng.shuffle(names)
    for v in names:
        if sum(o["type"] == "code.ident" for o in out) >= args.per_doc: break
        p = rng.choice([q for q in occ[v][1:] if q > 1200])
        ls = text.rfind("\n", 0, p) + 1; line = text[ls:text.find("\n", p) if text.find("\n", p) >= 0 else len(text)]
        if line.lstrip().startswith(("//", "#", "*", "/*")) or line[:p - ls].count('"') % 2 or line[:p - ls].count("'") % 2: continue
        alts = [w for w in occ if w != v and w.lower() not in KEYWORDS and len(occ[w]) >= 2 and min(occ[w]) < p and style(w) == style(v)
                and abs(len(w) - len(v)) <= 4]
        if not alts: continue
        w = rng.choice(alts); new_text = text[:p] + w + text[p + len(v):]
        if chk and not chk(new_text): continue
        it = item(doc, "code.ident", text, p, p + len(v), w, args, False, dict(orig=v, new=w), line_mode=True)
        if it: out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--prefix", type=int, default=2000); ap.add_argument("--per-doc", type=int, default=2)
    ap.add_argument("--cap", type=int, default=4000); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); counts = {}
    df = {}                                                                      # document frequency of Chinese terms
    for f in sorted(glob.glob(os.path.join(args.data, "*.jsonl"))):
        for l in open(f):
            d = json.loads(l)
            if is_zh(d):
                for g in zh_terms(d["text"]): df[g] = df.get(g, 0) + 1
    for f in sorted(glob.glob(os.path.join(args.data, "*.jsonl"))):
        dom = os.path.basename(f)[:-6]
        if dom == "en_wiki_old": continue                                        # memorisation control set, not fresh
        items = []
        for l in open(f):
            doc = json.loads(l); text = doc["text"]; zh = is_zh(doc)
            rng = random.Random(f"{args.seed}:{doc['id']}")
            if dom == "code":
                items += gen_code(doc, text, rng, args); continue
            items += gen_entity(doc, text, rng, args, zh)
            if zh: items += gen_zh_terms(doc, text, rng, args, df)
            items += gen_replace_list(doc, text, rng, args, zh, ZH_CONNECT if zh else EN_CONNECT, "lang.connect")
            items += gen_order(doc, text, rng, args, zh)
            if not zh: items += gen_replace_list(doc, text, rng, args, zh, EN_AGREE, "lang.agree")
            if dom.startswith(("arxiv", "se_math", "se_sci", "se_reason")) or "$" in text:
                items += gen_arith(doc, text, rng, args, zh) + gen_formula(doc, text, rng, args, zh)
        rng = random.Random(f"{args.seed}:{dom}"); by = {}
        for it in items: by.setdefault(it["type"], []).append(it)
        with open(os.path.join(args.out, dom + ".jsonl"), "w") as w:
            for t, lst in sorted(by.items()):
                rng.shuffle(lst)
                for it in lst[:args.cap]: w.write(json.dumps(it, ensure_ascii=False) + "\n")
                counts.setdefault(dom, {})[t] = min(len(lst), args.cap)
        print(dom, counts.get(dom), flush=True)
    tot = {}
    for d in counts.values():
        for t, n in d.items(): tot[t] = tot.get(t, 0) + n
    json.dump(dict(counts=counts, by_type=tot, total=sum(tot.values()), args=vars(args)), open(os.path.join(args.out, "MANIFEST.json"), "w"), indent=1)
    print("TOTAL", sum(tot.values()), tot)


if __name__ == "__main__":
    main()
