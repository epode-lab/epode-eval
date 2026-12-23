#!/usr/bin/env python3
"""build_split.py OUT_DIR NAME SRC.jsonl[:domain] ... : Epode held-out suite, one split (dev or sealed) from fetched fresh documents.

Every document is cut to at most CAP UTF-8 bytes (default 6,000) at a character boundary, preferably at the last line break after
2/3 of the cap, so the stored text IS what every model is scored on, whatever its tokenizer (bits per byte are tokenizer-free) and
every model with a 4,096-token context sees the whole document. Records keep id, domain, sub, source, url, created, license.
Writes OUT_DIR/<domain>.jsonl, OUT_DIR/MANIFEST.json (counts, bytes, date ranges, licences per domain) and OUT_DIR/SHA256SUMS.
Exact duplicates and documents shorter than MIN bytes after the cut are dropped; ids must be unique across the split."""
import collections, hashlib, json, os, sys

CAP, MIN = int(os.environ.get("CAP", 6000)), int(os.environ.get("MIN", 800))


def cut(text):
    b = text.encode("utf-8")
    if len(b) <= CAP:
        return text
    s = b[:CAP].decode("utf-8", errors="ignore")
    nl = s.rfind("\n")
    return s[:nl] if nl >= len(s) * 2 // 3 else s


def main():
    out, name, srcs = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    by, seen_id, seen_txt = collections.defaultdict(list), set(), set()
    for spec in srcs:
        path, _, dom = spec.partition(":")
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            d = dom or r["domain"]
            t = cut(r["text"]).strip()
            h = hashlib.sha256(t.encode()).hexdigest()
            if len(t.encode()) < MIN or h in seen_txt:
                continue
            assert r["id"] not in seen_id, r["id"]
            seen_id.add(r["id"]); seen_txt.add(h)
            by[d].append(dict(id=r["id"], domain=d, sub=r.get("sub", ""), source=r.get("source", ""), url=r.get("url", ""),
                              created=r.get("created", ""), license=r.get("license", ""), text=t, bytes=len(t.encode())))
    man = dict(name=name, cap_bytes=CAP, min_bytes=MIN, domains={})
    for d, rs in sorted(by.items()):
        rs.sort(key=lambda r: r["id"])
        with open(os.path.join(out, f"{d}.jsonl"), "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        man["domains"][d] = dict(docs=len(rs), bytes=sum(r["bytes"] for r in rs),
                                 created=[min(r["created"] for r in rs)[:10], max(r["created"] for r in rs)[:10]],
                                 licenses=dict(collections.Counter(r["license"] for r in rs).most_common()))
    man["docs"] = sum(v["docs"] for v in man["domains"].values())
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for fn in sorted(os.listdir(out)):
            if fn.endswith(".jsonl") or fn == "MANIFEST.json":
                f.write(hashlib.sha256(open(os.path.join(out, fn), "rb").read()).hexdigest() + "  " + fn + "\n")
    print(json.dumps({k: (v["docs"], v["bytes"]) for k, v in man["domains"].items()}), man["docs"])


if __name__ == "__main__":
    main()
