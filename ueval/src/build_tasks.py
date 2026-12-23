#!/usr/bin/env python3
"""build_tasks.py UEVAL_JSONL OUT_DIR [ROOT]  -- lm-eval 0.4 tasks for UEval v1.2 (2026-12-05; v1.2 = whole-string scoring).

OUT_DIR/data/<family>_<lang>_L<level>.jsonl   {context, blind, choices, gold}
OUT_DIR/lm_tasks/ueval_<cell>.yaml             scored task: context -> choices (log-likelihood multiple choice)
OUT_DIR/lm_tasks/ueval_blind_<cell>.yaml       control: only the answer cue line ('Answer:', 'A:', 'The program prints:' ...; empty for the
                                               two real-text families), so it shows how much a model gets from the choices alone
Tags: ueval (all 68 scored cells), ueval_<family>, ueval_blind. Metrics acc, acc_norm, p_gold (utils_ueval.py; lm-eval's brier_score fails when a cell mixes 3- and 4-choice items). target_delimiter is empty:
the choices already carry their leading space (en). Data paths point at ROOT/data (default: OUT_DIR)."""
import collections, json, os, sys

src, out = sys.argv[1], sys.argv[2]
root = sys.argv[3] if len(sys.argv) > 3 else os.path.abspath(out)
os.makedirs(f"{out}/data", exist_ok=True); os.makedirs(f"{out}/lm_tasks", exist_ok=True)
cells = collections.defaultdict(list)
for l in open(src):
    r = json.loads(l)
    cells[f"{r['family']}_{r['lang']}_L{r['level']}"].append(r)
YAML = """task: {task}
tag:
{tags}
dataset_path: json
dataset_kwargs:
  data_files:
    test: {root}/data/{cell}.jsonl
test_split: test
output_type: multiple_choice
doc_to_text: ""
doc_to_choice: {field}
doc_to_target: gold
target_delimiter: ""
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
  - metric: acc_norm
    aggregation: mean
    higher_is_better: true
  - metric: p_gold
    aggregation: mean
    higher_is_better: true
process_results: !function utils_ueval.{pr}
metadata:
  version: 1.0
"""
import shutil
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils_ueval.py"), f"{out}/lm_tasks/utils_ueval.py")
names = []
for cell, rs in sorted(cells.items()):
    fam = cell.split("_")[0]
    with open(f"{out}/data/{cell}.jsonl", "w") as f:
        for r in rs:
            blind = "" if fam in ("cohere", "natural") else r["context"].rsplit("\n", 1)[-1]
            # v1.2: whole-string scoring. Each request is ("", context + choice); the bare context is one extra request (dropped from
            # the choices by utils_ueval) so the choice's own log-likelihood = ll(context + choice) - ll(context). lm-eval's split scoring
            # (tokens of context + choice minus the tokens of the context) breaks when a tokenizer merges across the boundary
            # (flagship tok17 3.2 % of pairs, Ling 25 %, some of them leaving an empty continuation).
            full = [r["context"] + c for c in r["choices"]] + ([r["context"]] if r["context"] else [])
            bfull = [blind + c for c in r["choices"]] + ([blind] if blind else [])
            f.write(json.dumps(dict(id=r["id"], context=r["context"], blind=blind, choices=r["choices"], gold=r["gold"], full=full,
                                    blind_full=bfull), ensure_ascii=False) + "\n")
    open(f"{out}/lm_tasks/ueval_{cell}.yaml", "w").write(
        YAML.format(task=f"ueval_{cell}", tags=f"  - ueval\n  - ueval_{fam}", root=root, cell=cell, field="full", pr="process_results"))
    open(f"{out}/lm_tasks/ueval_blind_{cell}.yaml", "w").write(
        YAML.format(task=f"ueval_blind_{cell}", tags="  - ueval_blind", root=root, cell=cell, field="blind_full", pr="process_results_blind"))
    names.append(cell)
json.dump(dict(cells=names, n={c: len(cells[c]) for c in names}), open(f"{out}/cells.json", "w"), indent=1)
print(len(names), "cells,", sum(len(v) for v in cells.values()), "items ->", out)
