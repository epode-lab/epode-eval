#!/usr/bin/env python3
"""score_items.py DATA_DIR NAME=ITEMS_JSONL [NAME=ITEMS_JSONL ...] [--json OUT]  (2026-12-05)

UEval scores from the per-item log-likelihood logs (utils_ueval.py, UEVAL_LOG). Per item: lls of every choice with the context ('main')
and with only the answer cue ('blind'). Two accuracies:
  raw  argmax ll(choice | context)                          (acc_norm per character for 'cohere', as in summarize_ueval.py)
  cal  argmax ll(choice | context) - ll(choice | cue only)  (pointwise mutual information: removes the model's prior for the choice
       text itself, e.g. a ' Yes' / ' No' bias or frequent names / numbers; the part that is left is what the context contributed)
Each is chance-normalised per cell, (acc - chance) / (1 - chance) * 100, and averaged over cells: UEval = mean over the 60 cells of the
8 scored families; 'natural' (word-order corruptions) is reported apart as a sanity floor (every healthy model is at ~100).
Also p_gold (softmax over raw lls, chance-normalised) and a paired bootstrap 95% interval of the score difference between consecutive
models (same items)."""
import collections, json, math, os, random, sys

D = sys.argv[1]
args = [a for a in sys.argv[2:] if "=" in a]
out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
meta = {}
for f in sorted(os.listdir(D)):
    if f.endswith(".jsonl"):
        cell = f[:-6]
        for l in open(os.path.join(D, f)):
            r = json.loads(l); meta[r["id"]] = (cell, len(r["choices"]), [len(c) for c in r["choices"]], r["gold"])
FAMS = ["entity", "logic", "order", "dialog", "persona", "cohere", "math", "code"]
ALL = FAMS + ["natural"]


def load(p):
    it = {}
    for l in open(p):
        r = json.loads(l); it[(r["id"], r["v"])] = r["lls"]
    return it


def item_scores(it):
    S = {}
    for iid, (cell, k, nch, g) in meta.items():
        m = it.get((iid, "main")); b = it.get((iid, "blind"))
        if m is None: continue
        fam = cell.split("_")[0]
        sc = [x / max(1, n) for x, n in zip(m, nch)] if fam == "cohere" else m
        raw = float(max(range(k), key=lambda i: sc[i]) == g)
        cal = float(max(range(k), key=lambda i: m[i] - b[i]) == g) if b else None
        mx = max(m); z = sum(math.exp(x - mx) for x in m); pg = math.exp(m[g] - mx) / z
        c = 1 / k
        S[iid] = dict(cell=cell, raw=(raw - c) / (1 - c) * 100, cal=None if cal is None else (cal - c) / (1 - c) * 100,
                      pg=(pg - c) / (1 - c) * 100)
    return S


def agg(S, key, fams=FAMS, ids=None):
    cells = collections.defaultdict(list)
    for iid, s in S.items():
        if ids is not None and iid not in ids: continue
        if s[key] is None or s["cell"].split("_")[0] not in fams: continue
        cells[s["cell"]].append(s[key])
    cm = {c: sum(v) / len(v) for c, v in cells.items()}
    return (sum(cm.values()) / len(cm) if cm else float("nan")), cm


models = []
for a in args:
    n, p = a.split("=", 1); models.append((n, item_scores(load(p))))
T = {}
for n, S in models:
    t = {}
    for key in ("raw", "cal", "pg"):
        tot, cm = agg(S, key)
        t[key] = tot
        t[key + "_family"] = {f: sum(v for c, v in cm.items() if c.startswith(f + "_")) / max(1, sum(1 for c in cm if c.startswith(f + "_"))) for f in FAMS}
        t[key + "_level"] = {l: sum(v for c, v in cm.items() if c.endswith(f"_L{l}")) / max(1, sum(1 for c in cm if c.endswith(f"_L{l}"))) for l in (1, 2, 3, 4)}
        t[key + "_lang"] = {g: sum(v for c, v in cm.items() if f"_{g}_" in c) / max(1, sum(1 for c in cm if f"_{g}_" in c)) for g in ("en", "zh")}
        t[key + "_cells"] = {c: round(v, 1) for c, v in sorted(cm.items())}
    t["natural_raw"] = agg(S, "raw", ["natural"])[0]
    T[n] = t

names = [n for n, _ in models]; w = max(9, *(len(n) for n in names))
print(f"{'':18s}" + "".join(f"{n:>{w + 1}s}" for n in names))
row = lambda lab, get: print(f"{lab:18s}" + "".join(f"{get(T[n]):>{w + 1}.1f}" for n in names))
for key, lab in (("raw", "UEval raw"), ("cal", "UEval calibrated"), ("pg", "UEval p_gold")):
    row(lab, lambda t, key=key: t[key])
for key, lab in (("raw", "raw"), ("cal", "calibrated")):
    print(f"-- {lab} by family / level / language")
    for f in FAMS: row(f"  {f}", lambda t, f=f, key=key: t[key + "_family"][f])
    for l in (1, 2, 3, 4): row(f"  L{l}", lambda t, l=l, key=key: t[key + "_level"][l])
    for g in ("en", "zh"): row(f"  {g}", lambda t, g=g, key=key: t[key + "_lang"][g])
row("natural (sanity)", lambda t: t["natural_raw"])

# paired bootstrap of consecutive differences (items resampled within cells)
rng = random.Random(0)
for (n1, S1), (n2, S2) in zip(models, models[1:]):
    common = [i for i in S1 if i in S2 and S1[i]["cell"].split("_")[0] in FAMS]
    by = collections.defaultdict(list)
    for i in common: by[S1[i]["cell"]].append(i)
    for key in ("raw", "cal", "pg"):
        if any(S1[i][key] is None or S2[i][key] is None for i in common): continue
        def diff(sample):
            return sum(sum(S2[i][key] - S1[i][key] for i in v) / len(v) for v in sample.values()) / len(sample)
        d0 = diff(by); bs = []
        for _ in range(1000):
            bs.append(diff({c: [rng.choice(v) for _ in v] for c, v in by.items()}))
        bs.sort()
        print(f"{n2} - {n1} {key:4s}: {d0:+.2f}  95% [{bs[25]:+.2f}, {bs[974]:+.2f}]")
if out_json: json.dump(T, open(out_json, "w"), indent=1)
