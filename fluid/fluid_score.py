#!/usr/bin/env python3
"""fluid_score.py: score a causal LM on fluid_v1 (knowledge-free reasoning items) by the probability of whole answer strings.

  python fluid_score.py --hf MODEL_DIR --data DIR --out OUT_PREFIX [--trust-remote-code] [--bos auto|none|ID] [--limit N]
  python fluid_score.py --epode CKPT.pt --data DIR --out OUT_PREFIX

For every item and each of its four answers the model's log-probability of " ANSWER\\n" after the prompt is summed over the answer's
tokens. The prompt and the prompt + answer are tokenized as whole strings and only the tokens after their common prefix are scored, so
the result is the probability of the same characters for every tokenizer. The same is done after the bare cue line ("Answer:" ...)
without the task: that "blind" score is what the model thinks of the answer string by itself.
  raw         the answer with the highest log-probability is the model's choice (headline since v2)
  blind       accuracy of choosing by the blind score alone: a check that the answer strings do not give the answer away (25 % = no leak)
  calibrated  the choice by log-probability minus blind log-probability (secondary; on v1 it added noise for every model: made-up
              names and words have large, arbitrary blind scores)
  score       chance-corrected raw accuracy, (acc - 0.25) / 0.75, so 0 = guessing and 1 = all correct
Outputs: OUT_PREFIX.json (per family and level, in-context curve of the induct family, "level reached" = highest level in a row with
calibrated accuracy >= 62.5 %), OUT_PREFIX.items.jsonl (per item: log-probabilities, blind log-probabilities, gold)."""
import argparse, glob, json, math, os, random, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fresh_text"))   # model loaders of fresh_text/world_score.py
from world_score import load_hf, load_epode


def plan(enc, start, prefix, answer):
    a = enc(prefix)[0]; b = enc(prefix + ' ' + answer + '\n')[0]; c = 0
    while c < min(len(a), len(b)) and a[c] == b[c]:
        c += 1
    off = 1 if start is not None else 0
    if off == 0 and c == 0:
        c = 1                                                           # no start token: the first token cannot be scored
    return ([start] if off else []) + b, c + off                       # token ids, index of the first scored token


def run(fwd, jobs, budget=24000):
    """jobs: list of (ids, first); returns the summed log-probability of ids[first:] for each."""
    out = [0.0] * len(jobs); order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][0])); i = 0
    while i < len(order):
        L = len(jobs[order[i]][0]); batch = []
        while i < len(order) and (len(batch) + 1) * max(L, len(jobs[order[i]][0])) <= budget and len(batch) < 256:
            L = max(L, len(jobs[order[i]][0])); batch.append(order[i]); i += 1
        if not batch:
            batch.append(order[i]); L = len(jobs[order[i]][0]); i += 1
        x = torch.zeros(len(batch), L, dtype=torch.long)
        for r, j in enumerate(batch):
            x[r, :len(jobs[j][0])] = torch.tensor(jobs[j][0])
        with torch.no_grad():
            lg = fwd(x.cuda())
        for r, j in enumerate(batch):
            ids, first = jobs[j]; tgt = torch.tensor(ids[first:], device=lg.device)
            lp = torch.log_softmax(lg[r, first - 1:len(ids) - 1].float(), -1)
            out[j] = float(lp.gather(1, tgt[:, None]).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument('--hf'); g.add_argument('--epode')
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--trust-remote-code', action='store_true'); ap.add_argument('--bos', default='auto'); ap.add_argument('--budget', type=int, default=24000)
    a = ap.parse_args()
    fwd, enc, start, info = load_hf(a.hf, a.trust_remote_code, a.bos) if a.hf else load_epode(a.epode)
    items = []
    for p in sorted(glob.glob(os.path.join(a.data, '*.jsonl'))):
        rs = [json.loads(l) for l in open(p)]
        if a.limit:                                                     # the same number from every level
            rs = [r for lv in range(1, 6) for r in [x for x in rs if x['level'] == lv][:a.limit]]
        items += rs
    t0 = time.time(); jobs = []
    for it in items:
        for o in it['options']:
            jobs.append(plan(enc, start, it['prompt'], o)); jobs.append(plan(enc, start, it['cue'], o))
    ll = run(fwd, jobs, a.budget); rows = []
    with open(a.out + '.items.jsonl', 'w') as fo:
        for k, it in enumerate(items):
            full = ll[8 * k:8 * k + 8:2]; blind = ll[8 * k + 1:8 * k + 8:2]; cal = [f - b for f, b in zip(full, blind)]
            row = dict(id=it['id'], family=it['family'], level=it['level'], shots=it['shots'], gold=it['gold'], ll=[round(v, 4) for v in full],
                       blind=[round(v, 4) for v in blind], raw=int(max(range(4), key=lambda i: full[i]) == it['gold']), cal=int(max(range(4), key=lambda i: cal[i]) == it['gold']),
                       blind_ok=int(max(range(4), key=lambda i: blind[i]) == it['gold']))
            rows.append(row); fo.write(json.dumps(row) + '\n')
    def acc(rs, k='raw'):
        return round(sum(r[k] for r in rs) / max(1, len(rs)), 4)
    sc = lambda x: round((x - 0.25) / 0.75, 4)
    res = dict(info, data=os.path.basename(os.path.normpath(a.data)), items=len(rows), seconds=round(time.time() - t0), families={})
    for fam in sorted({r['family'] for r in rows}):
        fr = [r for r in rows if r['family'] == fam]; lv = {}; reached = 0
        for L in range(1, 6):
            lr = [r for r in fr if r['level'] == L]; lv[f'L{L}'] = dict(n=len(lr), raw=acc(lr), cal=acc(lr, 'cal'))
            if reached == L - 1 and acc(lr) >= 0.625:
                reached = L
        res['families'][fam] = dict(n=len(fr), raw=acc(fr), cal=acc(fr, 'cal'), blind=acc(fr, 'blind_ok'), score=sc(acc(fr)), level_reached=reached, levels=lv)
        if fam == 'induct':
            res['families'][fam]['by_shots'] = {str(s): acc([r for r in fr if r['shots'] == s]) for s in sorted({r['shots'] for r in fr})}
    F = res['families']; res['overall'] = dict(score=round(sum(v['score'] for v in F.values()) / len(F), 4), cal=round(sum(v['cal'] for v in F.values()) / len(F), 4),
                                               raw=round(sum(v['raw'] for v in F.values()) / len(F), 4), blind=round(sum(v['blind'] for v in F.values()) / len(F), 4), mean_level_reached=round(sum(v['level_reached'] for v in F.values()) / len(F), 2))
    json.dump(res, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps(res['overall']), {f: [v['raw'], v['level_reached']] for f, v in F.items()}, f"{res['seconds']}s")


if __name__ == '__main__':
    main()
