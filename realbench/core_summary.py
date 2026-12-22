#!/usr/bin/env python3
"""core_summary.py CORE_DIR RESULTS_DIR [--min-models 3]  (RealBench v1, 2026-12-22)

Tables for the core set from results/core_NAME.items.jsonl.gz:
  - per model: accuracy on all items, on medium + hard (the scored part: the reference model could not tell the two strings apart
    without the prefix), on hard only, and the pairwise log-loss (bits) on medium + hard; 95 % interval by resampling documents
  - per family (language / maths / code) and per item type, medium + hard accuracy
  - item check: per item type, the share of medium + hard items that no model passes and that every model passes, and the rank
    correlation of each type's accuracy with the models' known order of strength (Spearman over the ranked families)"""
import argparse, collections, glob, gzip, json, math, os, random

ORDER = [["note05", "verse1", "canto33", "saga7"], ["q3_06", "q3_17", "q3_4", "q3_8"]]   # known orders of strength


def spearman(xs):
    n = len(xs); r = sorted(range(n), key=lambda i: xs[i]); rk = [0] * n
    for k, i in enumerate(r): rk[i] = k
    return 1 - 6 * sum((rk[i] - i) ** 2 for i in range(n)) / (n * (n * n - 1)) if n > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("core"); ap.add_argument("results"); a = ap.parse_args()
    meta = {}
    for f in glob.glob(os.path.join(a.core, "*.jsonl")):
        for l in open(f):
            it = json.loads(l); meta[it["id"]] = (it["tier"], it["type"], it["domain"], it["id"].split("#")[0])
    res = {}
    for f in sorted(glob.glob(os.path.join(a.results, "core_*.items.jsonl.gz"))):
        n = os.path.basename(f)[5:-15]; res[n] = {}
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            if r["id"] in meta: res[n][r["id"]] = r["d"]
    models = list(res); ids = sorted(set.intersection(*[set(v) for v in res.values()])) if res else []
    scored = [i for i in ids if meta[i][0] in ("medium", "hard")]
    docs = collections.defaultdict(list)
    for i in scored: docs[meta[i][3]].append(i)
    dl = list(docs); rng = random.Random(0)
    def acc(n, sel): return 100 * sum(res[n][i] > 0 for i in sel) / max(1, len(sel))
    def xent(n, sel): return sum(math.log1p(math.exp(-res[n][i])) if res[n][i] > -30 else -res[n][i] for i in sel) / max(1, len(sel)) / math.log(2)
    print(f"items scored by every model: {len(ids)} (medium + hard: {len(scored)}, hard: {sum(meta[i][0] == 'hard' for i in ids)}), models: {len(models)}")
    print(f"{'model':16} {'all':>6} {'med+hard':>9} {'95% CI':>13} {'hard':>6} {'log-loss':>9}")
    for n in sorted(models, key=lambda n: -acc(n, scored)):
        bs = []
        for _ in range(200):
            s = [i for d in (rng.choice(dl) for _ in dl) for i in docs[d]]; bs.append(acc(n, s))
        bs.sort(); hard = [i for i in scored if meta[i][0] == "hard"]
        print(f"{n:16} {acc(n, ids):6.2f} {acc(n, scored):9.2f} {bs[5]:6.2f}-{bs[194]:5.2f} {acc(n, hard):6.2f} {xent(n, scored):9.4f}")
    fam = lambda t: t.split(".")[0]
    for key, name in ((fam, "family"), (lambda t: t, "type")):
        groups = collections.defaultdict(list)
        for i in scored: groups[key(meta[i][1])].append(i)
        print(f"\nmedium + hard accuracy by {name}")
        print(f"{name:14} {'n':>6} " + " ".join(f"{m[:9]:>9}" for m in models) + "   none%  all%  rho(ours) rho(qwen)")
        for g, sel in sorted(groups.items()):
            none = 100 * sum(all(res[m][i] <= 0 for m in models) for i in sel) / len(sel)
            alls = 100 * sum(all(res[m][i] > 0 for m in models) for i in sel) / len(sel)
            rhos = []
            for fam_order in ORDER:
                have = [m for m in fam_order if m in res]; rhos.append(spearman([acc(m, sel) for m in have]) if len(have) >= 3 else float("nan"))
            print(f"{g:14} {len(sel):6} " + " ".join(f"{acc(m, sel):9.2f}" for m in models) + f"  {none:6.1f} {alls:5.1f}  {rhos[0]:8.2f} {rhos[1]:8.2f}")


if __name__ == "__main__":
    main()
