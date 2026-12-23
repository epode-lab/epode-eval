#!/usr/bin/env python3
"""summarize_ueval.py CELLS_DATA_DIR NAME=RESULT_JSON [NAME=RESULT_JSON ...]  (2026-12-05)

Reads lm-eval result files (flag_eval.py output or a peer run's group json; both keep lm-eval's 'results' dict) and prints, per model:
  - UEval score = mean over the 68 cells of the chance-normalised accuracy  (acc - chance) / (1 - chance)   [0 = guessing, 100 = perfect]
    (acc_norm for 'cohere', whose choices differ in length; plain acc elsewhere)
  - per family (mean over lang x level), per level (mean over families), en vs zh
  - p_gold (mean probability on the gold choice, chance-normalised the same way): moves before accuracy does
  - blind control: the same score with the context removed (should stay near 0; a high value = the choices alone give it away)
Writes nothing; --json OUT also dumps the table."""
import collections, json, os, sys

args = [a for a in sys.argv[2:] if "=" in a]
out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
D = sys.argv[1]
chance = {}
for f in sorted(os.listdir(D)):
    if f.endswith(".jsonl"):
        rs = [json.loads(l) for l in open(os.path.join(D, f))]
        chance[f[:-6]] = sum(1 / len(r["choices"]) for r in rs) / len(rs)
FAMS = ["entity", "logic", "order", "dialog", "persona", "cohere", "natural", "math", "code"]


def metric(res, task, cell):
    r = res.get(task)
    if not r: return None
    fam = cell.split("_")[0]
    acc = r.get("acc_norm,none" if fam == "cohere" else "acc,none"); pg = r.get("p_gold,none")
    c = chance[cell]
    return dict(acc=acc, norm=(acc - c) / (1 - c) * 100, pg=(pg - c) / (1 - c) * 100 if pg is not None else None)


table = {}
for a in args:
    name, path = a.split("=", 1)
    res = json.load(open(path))["results"]
    cells = {c: metric(res, f"ueval_{c}", c) for c in chance}
    blind = {c: metric(res, f"ueval_blind_{c}", c) for c in chance}
    cells = {c: v for c, v in cells.items() if v}; blind = {c: v for c, v in blind.items() if v}
    mean = lambda vs: sum(vs) / len(vs) if vs else float("nan")
    T = dict(n_cells=len(cells), score=mean([v["norm"] for v in cells.values()]), p_gold=mean([v["pg"] for v in cells.values()]),
             blind=mean([v["norm"] for v in blind.values()]), blind_p_gold=mean([v["pg"] for v in blind.values()]))
    T["family"] = {f: mean([v["norm"] for c, v in cells.items() if c.startswith(f + "_")]) for f in FAMS}
    T["family_pg"] = {f: mean([v["pg"] for c, v in cells.items() if c.startswith(f + "_")]) for f in FAMS}
    T["level"] = {l: mean([v["norm"] for c, v in cells.items() if c.endswith(f"_L{l}")]) for l in (1, 2, 3, 4)}
    T["lang"] = {g: mean([v["norm"] for c, v in cells.items() if f"_{g}_" in c]) for g in ("en", "zh")}
    T["cells"] = {c: round(v["norm"], 1) for c, v in sorted(cells.items())}
    T["blind_family"] = {f: mean([v["norm"] for c, v in blind.items() if c.startswith(f + "_")]) for f in FAMS}
    table[name] = T

names = list(table)
w = max(8, *(len(n) for n in names))
print(f"{'':16s}" + "".join(f"{n:>{w + 1}s}" for n in names))
row = lambda lab, get: print(f"{lab:16s}" + "".join(f"{get(table[n]):>{w + 1}.1f}" for n in names))
row("UEval score", lambda t: t["score"]); row("  p_gold", lambda t: t["p_gold"]); row("blind control", lambda t: t["blind"])
for f in FAMS: row(f"  {f}", lambda t, f=f: t["family"][f])
for l in (1, 2, 3, 4): row(f"  level L{l}", lambda t, l=l: t["level"][l])
for g in ("en", "zh"): row(f"  {g}", lambda t, g=g: t["lang"][g])
print("p_gold by family:")
for f in FAMS: row(f"  {f}", lambda t, f=f: t["family_pg"][f])
print("blind control by family:")
for f in FAMS: row(f"  {f}", lambda t, f=f: t["blind_family"][f])
if out_json: json.dump(table, open(out_json, "w"), indent=1)
