#!/usr/bin/env python3
"""clean_world.py RAW_DIR OUT_DIR  (2026-12-21): builds the formal world_v1 set from the raw fetch.
  - reads every RAW_DIR/*.jsonl; a record keeps id, domain, sub, source, url, created, license, text
  - drops: repeated ids (med_bio.jsonl is a copy of med_bio_a.jsonl), texts under 500 bytes, exact repeats of the normalised text
    (lower case, whitespace collapsed), and, outside code, texts whose first 400 normalised characters repeat (same article fetched twice
    with a different tail); code is exempt because many files share a licence header
  - drops domains with fewer than 50 documents (news_zh has 1)
  - writes OUT_DIR/<domain>.jsonl (sorted by id) and OUT_DIR/MANIFEST.json (documents, bytes, sha256 per file, what was dropped and why)"""
import sys, os, glob, json, hashlib, re, collections
raw, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
seen_id, seen_full, seen_pre = set(), set(), set(); drop = collections.Counter(); dom = collections.defaultdict(list)
for p in sorted(glob.glob(os.path.join(raw, "*.jsonl"))):
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        try: d = json.loads(line)
        except Exception: drop["bad_json"] += 1; continue
        t = d.get("text") or ""; i = d.get("id"); g = d.get("domain")
        if not i or not g: drop["no_id_or_domain"] += 1; continue
        if i in seen_id: drop["repeat_id"] += 1; continue
        seen_id.add(i)
        if len(t.encode("utf-8")) < 500: drop["under_500_bytes"] += 1; continue
        n = re.sub(r"\s+", " ", t.lower()).strip(); h = hashlib.sha1(n.encode()).hexdigest()
        if h in seen_full: drop["repeat_text"] += 1; continue
        seen_full.add(h)
        if not g.startswith("code"):
            hp = hashlib.sha1(n[:400].encode()).hexdigest()
            if hp in seen_pre: drop["repeat_first_400_chars"] += 1; continue
            seen_pre.add(hp)
        dom[g].append({k: d.get(k) for k in ("id", "domain", "sub", "source", "url", "created", "license", "text")})
man = {"built": "2026-12-21", "raw_dir": raw, "dropped": dict(drop), "domains": {}}
for g in sorted(dom):
    if len(dom[g]) < 50: man["dropped"]["domain_under_50_docs:" + g] = len(dom[g]); continue
    recs = sorted(dom[g], key=lambda r: r["id"]); fp = os.path.join(out, g + ".jsonl")
    with open(fp, "w", encoding="utf-8") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man["domains"][g] = {"docs": len(recs), "bytes": sum(len(r["text"].encode("utf-8")) for r in recs), "sha256": hashlib.sha256(open(fp, "rb").read()).hexdigest()}
man["docs"] = sum(v["docs"] for v in man["domains"].values()); man["bytes"] = sum(v["bytes"] for v in man["domains"].values())
json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1, ensure_ascii=False)
print("docs", man["docs"], "MB", round(man["bytes"] / 1e6, 1), "dropped", man["dropped"]); print({g: v["docs"] for g, v in man["domains"].items()})
