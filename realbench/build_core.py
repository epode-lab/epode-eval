#!/usr/bin/env python3
"""build_core.py ITEMS_DIR REF_EN.items.jsonl.gz REF_ZH.items.jsonl.gz EXCLUDE_IDS OUT_DIR [--easy-share 0.15]  (RealBench v1, 2026-12-22)

Difficulty tiers from two neutral reference models that take part in no comparison (GPT-2 Large, 2019, for English and code; the
2020 Chinese GPT-2 for Chinese documents). Rule fixed before any compared model is scored:
  easy    the reference model already prefers the real text WITHOUT the prefix (db > 0): the change is visible locally
  medium  it needs the prefix (db <= 0, d > 0)
  hard    it fails even with the prefix (d <= 0)
The core set keeps every medium and hard item and a seeded --easy-share sample of the easy ones (so easy items still anchor the
scale), drops items from excluded documents (stale arXiv papers, leaked documents), and stores the tier in item["tier"]."""
import argparse, glob, gzip, json, os, random


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("items"); ap.add_argument("ref_en"); ap.add_argument("ref_zh"); ap.add_argument("exclude"); ap.add_argument("out")
    ap.add_argument("--easy-share", type=float, default=0.15); a = ap.parse_args()
    ref = {}
    for p in (a.ref_en, a.ref_zh):                                               # the Chinese reference overrides for Chinese documents
        for l in gzip.open(p, "rt"):
            r = json.loads(l); ref[r["id"]] = (r["d"], r["db"])
    excl = {l.strip() for l in open(a.exclude) if l.strip()}
    os.makedirs(a.out, exist_ok=True); counts = {}
    for f in sorted(glob.glob(os.path.join(a.items, "*.jsonl"))):
        dom = os.path.basename(f)[:-6]; rng = random.Random(f"core:{dom}"); keep = []
        for l in open(f):
            it = json.loads(l); doc = it["id"].split("#")[0]
            if doc in excl or it["id"] not in ref: continue
            d, db = ref[it["id"]]
            tier = "easy" if db > 0 else ("medium" if d > 0 else "hard")
            c = counts.setdefault(it["type"], {"easy": 0, "medium": 0, "hard": 0, "kept": 0}); c[tier] += 1
            if tier == "easy" and rng.random() >= a.easy_share: continue
            it["tier"] = tier; keep.append(it); c["kept"] += 1
        with open(os.path.join(a.out, dom + ".jsonl"), "w") as w:
            for it in keep: w.write(json.dumps(it, ensure_ascii=False) + "\n")
    tot = {k: sum(c[k] for c in counts.values()) for k in ("easy", "medium", "hard", "kept")}
    json.dump(dict(by_type=counts, total=tot, easy_share=a.easy_share, reference=dict(en="openai-community/gpt2-large", zh="uer/gpt2-chinese-cluecorpussmall"),
                   excluded_docs=len(excl)), open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)
    print(json.dumps(tot)); [print(t, c) for t, c in sorted(counts.items())]


if __name__ == "__main__":
    main()
