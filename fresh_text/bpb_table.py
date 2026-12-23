# bpb_table.py DATA_DIR RESULTS_DIR (2026-12-21): per-domain BPB and top-1 on the cleaned world_v1 set (data/, 10,011 docs) for every scored model.
# Models scored on the raw set before cleaning (Odyssey 37000) are restricted to the cleaned document ids from their per-document file.
import json, glob, os, sys, collections
DATA, R = sys.argv[1], sys.argv[2]
keep = {}
# 2026-12-22: results/exclude_eval.txt drops 78 arXiv papers first submitted before 2026-11 (the OAI date was a version date) and 59
# documents with > 10 % of 25-token pieces found in our training data (leak scan)
XF = os.path.join(R, "exclude_eval.txt")
EXCL = {l.strip() for l in open(XF) if l.strip()} if os.path.exists(XF) else set()
for p in glob.glob(os.path.join(DATA, "*.jsonl")):
    for l in open(p):
        d = json.loads(l)
        if d["id"] not in EXCL: keep[d["id"]] = d["domain"]
runs = {}
for f in sorted(glob.glob(R + "/*.docs.jsonl")):
    n = os.path.basename(f)[:-len(".docs.jsonl")]; acc = collections.defaultdict(lambda: [0.0, 0, 0])
    seen = 0
    for l in open(f):
        r = json.loads(l)
        if r["id"] not in keep: continue
        seen += 1; a = acc[keep[r["id"]]]; a[0] += r["bits"]; a[1] += r["bytes"]; a[2] += r["top1_bytes"]
    if seen < len(keep) * 0.99: print("skip", n, seen, "of", len(keep)); continue
    runs[n] = {g: (v[0] / v[1], v[2] / v[1]) for g, v in acc.items()}
doms = sorted(next(iter(runs.values())))
order = sorted(runs, key=lambda n: sum(runs[n][g][0] for g in doms) / len(doms))
print("model".ljust(30), "macro_bpb top1  ", " ".join(g[:9].rjust(9) for g in doms))
for n in order:
    m = sum(runs[n][g][0] for g in doms) / len(doms); t = sum(runs[n][g][1] for g in doms) / len(doms)
    print(n.ljust(30), f"{m:.4f}   {t:.3f} ", " ".join(f"{runs[n][g][0]:9.3f}" for g in doms))
