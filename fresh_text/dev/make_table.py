"""make_table.py RESULTS_DIR: markdown table of per-domain byte-level BPB (lower is better) for every *.json result in RESULTS_DIR.
Columns are domains plus the macro mean; rows are sorted by macro BPB. A second table shows the macro over all domains except zh_wiki,
because some peers (OLMoE) barely saw Chinese and that one domain dominates their macro."""
import json, glob, os, sys

NAMES = {
    "allenai_OLMoE-1B-7B-0125": "OLMoE-1B-7B-0125 (1.3B act / 6.9B)",
    "Qwen_Qwen1.5-MoE-A2.7B": "Qwen1.5-MoE-A2.7B (2.7B act / 14.3B)",
    "deepseek-ai_DeepSeek-V2-Lite": "DeepSeek-V2-Lite (2.4B act / 15.7B)",
    "Qwen_Qwen3-30B-A3B-Base": "Qwen3-30B-A3B-Base (3.3B act / 30.5B)",
    "odyssey_ramp34750": "Odyssey 15B ramp 34750 (1.87B act / 15.1B)",
}


def main(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        if "domains" not in r:
            continue
        name = NAMES.get(os.path.basename(f)[:-5], os.path.basename(f)[:-5])
        doms = {k: v["bpb"] for k, v in r["domains"].items()}
        no_zh = [v for k, v in doms.items() if k != "zh_wiki"]
        rows.append((r["macro_bpb"], name, doms, sum(no_zh) / len(no_zh), r.get("docs"), r.get("truncated_docs")))
    rows.sort()
    domains = sorted(rows[0][2])
    print("| Model | macro | macro w/o zh | " + " | ".join(domains) + " |")
    print("|---|---|---|" + "---|" * len(domains))
    for macro, name, doms, nozh, n, tr in rows:
        best = lambda k: min(x[2][k] for x in rows)
        cells = [(f"**{doms[k]:.4f}**" if doms[k] == best(k) else f"{doms[k]:.4f}") for k in domains]
        print(f"| {name} | {macro:.4f} | {nozh:.4f} | " + " | ".join(cells) + " |")
    print(f"\n{rows[0][4]} docs; byte-level BPB, lower is better; bold = best per domain.")


if __name__ == "__main__":
    main(sys.argv[1])
