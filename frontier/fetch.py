#!/usr/bin/env python3
"""python frontier/fetch.py DIR: download the frontier benchmark sets from the Hugging Face Hub and save them under DIR (datasets
save_to_disk format) for run.py. Humanity's Last Exam (cais/hle) is gated: accept its terms on the Hub and log in first."""
import json
import sys

from datasets import load_dataset

SOURCES = {
    "olympiad": (("Hothan/OlympiadBench", "OE_TO_maths_en_COMP"), {}),
    "simpleqa": (("basicv8vc/SimpleQA",), {}),
    "hle": (("cais/hle",), {}),
    # a script dataset: its loader runs on this machine, so it is fixed to the commit that was read (2026-12-24; last changed 2025-06-05)
    "lcb": (("livecodebench/code_generation_lite",), {"version_tag": "release_v6", "trust_remote_code": True,
                                                       "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"}),
    "aime24": (("Maxwell-Jia/AIME_2024",), {}),
    "aime25": (("yentinglin/aime_2025",), {}),
}


def main():
    out, sizes = sys.argv[1], {}
    for name, (args, kw) in SOURCES.items():
        try:
            ds = load_dataset(*args, **kw)
            ds.save_to_disk(f"{out}/{name}")
            sizes[name] = {s: len(ds[s]) for s in ds}
        except Exception as e:  # keep going: one gated or moved set should not stop the others
            sizes[name] = "FAILED " + repr(e)[:200]
        print(name, sizes[name], flush=True)
    json.dump(sizes, open(f"{out}/fetch.json", "w"), indent=1)
    failed = [k for k, v in sizes.items() if isinstance(v, str)]
    if failed:
        print("not fetched: " + ", ".join(failed), flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
