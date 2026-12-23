#!/usr/bin/env python3
"""gen_fluid.py OUT_DIR [N_PER_CELL=200] [SEED=20261222] — "fluid_v2": reasoning items that need no world knowledge (2026-12-21).

v2 changes (from the v1 scores of 7 models, 0.5B-15B): every family now runs from a level that small models pass to one that a 4B
model mostly fails. In v1 the state-tracking and invented-operator families sat at chance for every model at every level, the first
level of variable binding was solved by every model (no signal), and order / rules jumped from easy to chance in one level. Levels changed:
  bind   hops 1,1,2,3,4 (v1: 0-4); level 2 adds unrelated links
  track  swaps 1,2,3,5,8 among 3-5 people (v1: 2-16 among 4-6)
  arith  level 1 = plain sum modulo m, then 1-3 nested operators with stated weights (v1: 1-5 nested)
  order  3,4,5,6,8 people (v1: 4-10)
  rules  1,2,3,5,7 steps (v1: 2-10)
Other families unchanged. New seed, so no item repeats v1.

Ten families x five levels. Every item is generated from a seed: made-up names, random numbers, rules stated inside the prompt. The
answer is computed by the generator, so more items (or harder levels) can be produced at any time, and nothing can have been seen in
training. Each item is a plain-text prompt that ends right before the answer, plus four answer strings (one correct). A model is scored
by the probability it gives each whole answer string (fluid_score.py), which does not depend on the tokenizer.

Families
  induct   infer a hidden list operation from 2 / 4 / 8 input-output examples, apply it to a new input (in-context learning curve)
  bind     follow 0-4 "the X of Y is Z" links among made-up entities
  track    who holds what after 2-16 swaps
  arith    evaluate nested expressions of operators defined in the prompt
  translate  translate a phrase with a made-up word table (levels 4-5: two tables in a chain)
  code     print-output of a small Python program with random variable names
  order    rank questions from pairwise comparisons
  seq      next term of a number sequence
  table    look-up, join, count and arg-max over a small table
  rules    apply 2-10 written steps to a number
All families except induct start with two solved examples of the same level, so the format is learned in context.
Record: id, family, level, shots, cue (the last line before the answer, used for the blind control), prompt, options, gold."""
import json, os, random, sys

OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20261222
CONS, VOW = 'bdfgklmnprstvz', 'aeiou'
COLORS = ['red', 'blue', 'green', 'yellow', 'black', 'white', 'pink', 'gray', 'brown', 'purple', 'orange', 'silver']
ITEMS = ['key', 'coin', 'map', 'ring', 'lamp', 'book', 'rope', 'bell']
TEAMS = ['North', 'South', 'East', 'West', 'Hill', 'River']
CITIES = ['Arden', 'Belmar', 'Corvin', 'Dalton', 'Elmont', 'Farley']


def word(r, used, cap=True):
    while True:
        w = ''.join(r.choice(CONS) + r.choice(VOW) for _ in range(r.choice((2, 2, 3)))) + r.choice(('', 'n', 'r', 's', 'k'))
        w = w.capitalize() if cap else w
        if w.lower() not in used:
            used.add(w.lower()); return w


def near(g, extra=()):
    """Plausible wrong numbers around g, nearest first."""
    out = []
    for d in list(extra) + [g + 1, g - 1, g + 2, g - 2, g + 3, g - 3, g * 2, g + 10, g - 10, g + 5, g - 5]:
        if d != g and d not in out:
            out.append(d)
    return [str(x) for x in out]


# ------------------------------------------------------------------ induct
E1 = {'rev': lambda x: x[::-1], 'asc': lambda x: sorted(x), 'desc': lambda x: sorted(x, reverse=True), 'rot1': lambda x: x[1:] + x[:1],
      'inc': lambda x: [(v + 1) % 10 for v in x], 'ends': lambda x: x[-1:] + x[1:-1] + x[:1]}
E2 = dict(E1, rot2=lambda x: x[2:] + x[:2], pairs=lambda x: [x[i ^ 1] if (i ^ 1) < len(x) else x[i] for i in range(len(x))],
          dbl=lambda x: [(2 * v) % 10 for v in x], drop=lambda x: x[::2], dec3=lambda x: [(v + 7) % 10 for v in x], rotr=lambda x: x[-1:] + x[:-1])
def make_fn(r, level):
    k = list(E2)
    if level == 1:
        a = r.choice(list(E1)); return a, E1[a]
    if level == 2:
        a = r.choice(k); return a, E2[a]
    if level == 3:
        a, b = r.sample(k, 2); return f'{a}>{b}', (lambda x, a=a, b=b: E2[b](E2[a](x)))
    if level == 4:
        a, b = r.sample(k, 2); return f'if({a},{b})', (lambda x, a=a, b=b: E2[a](x) if x[0] > x[-1] else E2[b](x))
    a, b, c = r.sample(k, 3); return f'if({a}>{c},{b}>{c})', (lambda x, a=a, b=b, c=c: E2[c](E2[a](x) if x[0] > x[-1] else E2[b](x)))
def g_induct(r, level, shots):
    for _ in range(200):
        name, f = make_fn(r, level); others = [make_fn(r, level) for _ in range(8)]
        xs = [[r.randrange(10) for _ in range(r.randint(4, 6))] for _ in range(shots + 1)]
        ex, q = xs[:-1], xs[-1]; g = f(q); pool, seen = [], {tuple(g)}
        for n2, f2 in others:
            o = f2(q)
            if tuple(o) in seen or all(f2(x) == f(x) for x in ex):      # must differ on the query and be ruled out by some example
                continue
            seen.add(tuple(o)); pool.append(' '.join(map(str, o)))
        if len(pool) >= 3 and len({tuple(f(x)) for x in ex}) == len(ex):
            s = lambda v: ' '.join(map(str, v))
            text = ''.join(f'Input: {s(x)}\nOutput: {s(f(x))}\n' for x in ex) + f'Input: {s(q)}\nOutput:'
            return text, s(g), pool
    return None


# ------------------------------------------------------------------ bind
RELS = ['leader', 'guard', 'twin', 'mentor', 'rival']
def g_bind(r, level):
    hops = [1, 1, 2, 3, 4][level - 1]; n_ent = [4, 6, 8, 10, 12][level - 1]; used = set()
    ents = [word(r, used) for _ in range(n_ent)]; cols = [r.choice(COLORS) for _ in ents]
    if len(set(cols)) < 4:
        return None
    chain = r.sample(ents, hops + 1); rels = [r.choice(RELS) for _ in range(hops)]; facts, taken = [], set()
    for i in range(hops):
        facts.append(f'The {rels[i]} of {chain[i]} is {chain[i + 1]}.'); taken.add((rels[i], chain[i]))
    for e, c in zip(ents, cols):
        facts.append(f'The color of {e} is {c}.')
    for _ in range([0, 3, 4, 6, 10][level - 1]):                       # extra links that are not on the path
        rel, a, b = r.choice(RELS), r.choice(ents), r.choice(ents)
        if a != b and (rel, a) not in taken:
            taken.add((rel, a)); facts.append(f'The {rel} of {a} is {b}.')
    r.shuffle(facts)
    q = 'the color of ' + ''.join(f'the {rels[i]} of ' for i in reversed(range(hops))) + chain[0]
    gold = cols[ents.index(chain[-1])]
    pool = [c for c in dict.fromkeys(cols) if c != gold]; r.shuffle(pool)
    return ' '.join(facts) + f'\nQuestion: What is {q}?\nAnswer:', gold, pool


# ------------------------------------------------------------------ track
def g_track(r, level):
    n = [3, 4, 4, 5, 5][level - 1]; k = [1, 2, 3, 5, 8][level - 1]; used = set()
    ag = [word(r, used) for _ in range(n)]; it = r.sample(ITEMS, n); hold = dict(zip(ag, it))
    lines = [f'{a} has the {i}.' for a, i in hold.items()]; touched = {a: 0 for a in ag}
    for _ in range(k):
        a, b = r.sample(ag, 2); hold[a], hold[b] = hold[b], hold[a]; touched[a] += 1; touched[b] += 1
        lines.append(f'{a} and {b} swap items.')
    if r.random() < 0.5:
        a = max(ag, key=lambda a: (touched[a], r.random()))
        return ' '.join(lines) + f'\nQuestion: What does {a} have now?\nAnswer:', 'the ' + hold[a], ['the ' + i for i in it if i != hold[a]] + ['the ' + i for i in ITEMS if i not in it]
    i = r.choice(it); who = next(a for a in ag if hold[a] == i); pool = [a for a in ag if a != who]; r.shuffle(pool)
    pool += [word(r, used) for _ in range(3)]                          # 3 people only: fill with names not in the story
    return ' '.join(lines) + f'\nQuestion: Who has the {i} now?\nAnswer:', who, pool


# ------------------------------------------------------------------ arith
def g_arith(r, level):
    m = r.choice((5, 7)); ops = {}
    for sym in ('#', '@')[:2 if level >= 4 else 1]:
        ops[sym] = (1, 1) if level == 1 else (r.randint(1, 3), r.randint(1, 3))
    depth = [1, 1, 2, 2, 3][level - 1]
    def build(d):
        if d == 0:
            v = r.randrange(m); return str(v), v
        s = r.choice(list(ops)); p, q = ops[s]
        if r.random() < 0.5:
            ls, lv = build(d - 1); rs, rv = build(0)
        else:
            ls, lv = build(0); rs, rv = build(d - 1)
        return f'({ls} {s} {rs})', (p * lv + q * rv) % m
    expr, val = build(depth)
    rule = ' '.join(f'a {s} b is the remainder when {p} times a plus {q} times b is divided by {m}.' for s, (p, q) in ops.items())
    pool = [str(x) for x in range(m) if x != val]; r.shuffle(pool)
    return f'{rule}\nQuestion: What is {expr[1:-1]}?\nAnswer:', str(val), pool


# ------------------------------------------------------------------ translate
TGT = COLORS + ['stone', 'river', 'bird', 'tree', 'house', 'cloud', 'fish', 'road']
def g_translate(r, level):
    size = [4, 6, 8, 6, 10][level - 1]; ln = [2, 3, 4, 3, 5][level - 1]; used = set()
    src = [word(r, used, False) for _ in range(size)]; tgt = r.sample(TGT, size); lines = []
    if level >= 4:
        mid = [word(r, used, False) for _ in range(size)]; order = list(range(size)); r.shuffle(order)
        lines += [f'In Old Speech, "{src[i]}" is "{mid[i]}".' for i in range(size)]
        lines += [f'"{mid[i]}" means {tgt[i]}.' for i in order]
    else:
        lines += [f'"{src[i]}" means {tgt[i]}.' for i in range(size)]
    idx = [r.randrange(size) for _ in range(ln)]; gold = ' '.join(tgt[i] for i in idx); pool = []
    for _ in range(30):                                                # wrong answers differ from the right one in a single word
        j = r.randrange(ln); alt = list(idx); alt[j] = r.choice([i for i in range(size) if i != idx[j]]); s = ' '.join(tgt[i] for i in alt)
        if s not in pool:
            pool.append(s)
    return ' '.join(lines) + f'\nQuestion: What does "{" ".join(src[i] for i in idx)}" mean?\nAnswer:', gold, pool


# ------------------------------------------------------------------ code
def g_code(r, level):
    used = set(); v = [word(r, used, False) for _ in range(5)]; a, b, c, d, e = v; A, B = r.randint(2, 9), r.randint(2, 9)
    if level == 1:
        src = f'{a} = {A}\n{b} = {B}\n{c} = {a} {r.choice("+-*")} {b}\n{d} = {c} {r.choice("+-")} {r.randint(1, 9)}'; out = d
    elif level == 2:
        src = f'{a} = {A}\n{b} = {B}\nif {a} {r.choice(("<", ">"))} {b}:\n    {c} = {a} * {r.randint(2, 4)} - {b}\nelse:\n    {c} = {a} + {b} * {r.randint(2, 4)}\n{d} = {c} + {a}'; out = d
    elif level == 3:
        src = f'{a} = {r.randint(0, 5)}\nfor {b} in range({r.randint(3, 6)}):\n    {a} = {a} + {b} * {r.randint(1, 3)}\n{d} = {a} - {r.randint(1, 5)}'; out = d
    elif level == 4:
        src = (f'{a} = {r.randint(0, 5)}\n{c} = {r.randint(1, 4)}\nfor {b} in range({r.randint(4, 7)}):\n    if {b} % 2 == {r.randint(0, 1)}:\n        {a} = {a} + {b} * {c}\n'
               f'    else:\n        {a} = {a} - {r.randint(1, 3)}\n{d} = {a} + {c}'); out = d
    else:
        xs = [r.randint(1, 9) for _ in range(r.randint(4, 6))]
        src = (f'{a} = {xs}\n{b} = 0\n{c} = {r.randint(3, 6)}\nfor {d} in {a}:\n    if {d} > {c}:\n        {b} = {b} + {d}\n    else:\n        {b} = {b} - 1\n'
               f'for {e} in range({r.randint(2, 3)}):\n    {b} = {b} * 2 - {e}\n{d} = {b} % {r.randint(7, 13)} + len({a})'); out = d
    env = {}; exec(src, {'__builtins__': {'range': range, 'len': len}}, env); g = env[out]
    return f'Program:\n{src}\nprint({out})\nOutput:', str(g), near(g)


# ------------------------------------------------------------------ order
def g_order(r, level):
    n = [3, 4, 5, 6, 8][level - 1]; adj, opp = r.choice((('taller', 'shortest'), ('older', 'youngest'), ('heavier', 'lightest'), ('faster', 'slowest')))
    top = {'taller': 'tallest', 'older': 'oldest', 'heavier': 'heaviest', 'faster': 'fastest'}[adj]; used = set()
    ents = [word(r, used) for _ in range(n)]                           # ents[0] is the top of the order
    facts = [f'{ents[i]} is {adj} than {ents[i + 1]}.' for i in range(n - 1)]; r.shuffle(facts)
    q, k = [(f'Who is the {top}?', 0), (f'Who is the {opp}?', n - 1), (f'Who is the second {top}?', 1), (f'Who is the second {opp}?', n - 2), (f'Who is the third {top}?', 2)][level - 1]
    pool = sorted((e for i, e in enumerate(ents) if i != k), key=lambda e: (abs(ents.index(e) - k), r.random()))   # nearest ranks first
    pool += [word(r, used) for _ in range(3)]                          # 3 people only: fill with names not in the story
    return ' '.join(facts) + f'\nQuestion: {q}\nAnswer:', ents[k], pool


# ------------------------------------------------------------------ seq
def g_seq(r, level):
    if level == 1:
        s, d = r.randint(1, 20), r.randint(2, 9); xs = [s + d * i for i in range(7)]; ex = [xs[-1] + d + 1, xs[-1] + d - 1]
    elif level == 2:
        s, a, b = r.randint(1, 15), r.randint(1, 6), r.randint(7, 12); xs = [s]
        for i in range(7): xs.append(xs[-1] + (a if i % 2 == 0 else b))
        ex = [xs[-2] + a, xs[-2] + b]
    elif level == 3:
        s, d, dd = r.randint(1, 9), r.randint(1, 5), r.randint(1, 4); xs = [s]
        for i in range(7): xs.append(xs[-1] + d + dd * i)
        ex = [2 * xs[-2] - xs[-3]]
    elif level == 4:
        p, q, dp, dq = r.randint(1, 9), r.randint(20, 40), r.randint(2, 5), r.randint(-4, -2); xs = []
        for i in range(5): xs += [p + dp * i, q + dq * i]
        xs = xs[:-1] + [xs[-1]]; ex = [xs[-2] + dp, xs[-2] + dq]
    else:
        a, b, c = r.randint(1, 4), r.randint(1, 4), r.randint(-2, 3); xs = [a, b]
        for i in range(7): xs.append(xs[-1] + xs[-2] + c)
        ex = [xs[-2] + xs[-3], 2 * xs[-2]]
    return 'Sequence: ' + ', '.join(map(str, xs[:-1])) + '\nNext number:', str(xs[-1]), near(xs[-1], ex)


# ------------------------------------------------------------------ table
def g_table(r, level):
    n = [5, 8, 8, 9, 10][level - 1]; used = set(); names = [word(r, used) for _ in range(n)]; teams = r.sample(TEAMS, 4)
    rows = [(nm, r.choice(teams), sc) for nm, sc in zip(names, r.sample(range(11, 99), n))]; city = dict(zip(teams, r.sample(CITIES, 4)))
    t1 = 'name | team | score\n' + '\n'.join(f'{a} | {b} | {c}' for a, b, c in rows)
    t2 = 'team | city\n' + '\n'.join(f'{t} | {c}' for t, c in city.items())
    x = r.choice(rows)
    if level == 1:
        q, g, pool = f'What is the score of {x[0]}?', str(x[2]), [str(o[2]) for o in rows if o is not x]
    elif level == 2:
        q, g, pool = f'Which team is {x[0]} in?', x[1], [t for t in teams if t != x[1]]
    elif level == 3:
        q, g, pool = f"In which city is {x[0]}'s team based?", city[x[1]], [c for c in city.values() if c != city[x[1]]]
    elif level == 4:
        t = x[1]; k = sum(o[1] == t for o in rows); q, g, pool = f'How many people are in team {t}?', str(k), [str(v) for v in (k + 1, k - 1, k + 2, k + 3, k - 2) if v >= 0]
    else:
        t = x[1]; grp = [o for o in rows if o[1] == t]
        if len(grp) < 2:
            return None
        best = max(grp, key=lambda o: o[2]); q, g = f'In which city is the team of the highest scorer of team {t} based, and who is that person?', f'{city[t]}, {best[0]}'
        pool = [f'{city[t]}, {o[0]}' for o in grp if o is not best] + [f'{c}, {best[0]}' for c in city.values() if c != city[t]]
    r.shuffle(pool) if level != 4 else None
    return (t1 + ('\n\n' + t2 if level in (3, 5) else '')) + f'\nQuestion: {q}\nAnswer:', g, pool


# ------------------------------------------------------------------ rules
def g_rules(r, level):
    k = [1, 2, 3, 5, 7][level - 1]; x = r.randint(2, 9); lines, trace = [f'Start with {x}.'], [x]
    for i in range(k):
        ch = r.choice(('add', 'sub', 'dbl', 'cond', 'tri') if x < 60 else ('sub', 'cond', 'half'))
        if ch == 'add':
            c = r.randint(2, 9); x += c; t = f'Add {c}.'
        elif ch == 'sub':
            c = r.randint(1, min(9, max(1, x - 1))); x -= c; t = f'Subtract {c}.'
        elif ch == 'dbl':
            x *= 2; t = 'Double it.'
        elif ch == 'tri':
            x *= 3; t = 'Multiply it by 3.'
        elif ch == 'half':
            x = x // 2 if x % 2 == 0 else x + 1; t = 'If it is even, halve it; otherwise add 1.'
        else:
            c = r.randint(2, 5); x = x - c if x % 2 == 0 else x + c; t = f'If it is even, subtract {c}; otherwise add {c}.'
        lines.append(f'Step {i + 1}: {t}'); trace.append(x)
    return '\n'.join(lines) + '\nQuestion: What is the final number?\nAnswer:', str(x), near(x, [v for v in reversed(trace[:-1]) if v != x][:2])


FAM = dict(induct=g_induct, bind=g_bind, track=g_track, arith=g_arith, translate=g_translate, code=g_code, order=g_order, seq=g_seq, table=g_table, rules=g_rules)


def make(fam, level, r, shots=None):
    for _ in range(300):
        t = FAM[fam](r, level, shots) if fam == 'induct' else FAM[fam](r, level)
        if not t:
            continue
        text, gold, pool = t; ds = [d for d in dict.fromkeys(pool) if d != gold][:3]
        if len(ds) == 3:
            return text, gold, ds
    raise RuntimeError((fam, level))


def main():
    os.makedirs(OUT, exist_ok=True); total = 0; pos = [0, 0, 0, 0]
    for fam in FAM:
        with open(f'{OUT}/{fam}.jsonl', 'w') as fo:
            for level in range(1, 6):
                for i in range(N):
                    r = random.Random(f'{SEED}:{fam}:{level}:{i}'); shots = (2, 4, 8)[i % 3] if fam == 'induct' else 2
                    text, gold, ds = make(fam, level, r, shots)
                    if fam != 'induct':                                 # two solved examples of the same level first
                        demos = []
                        for j in range(2):
                            dt, dg, _ = make(fam, level, random.Random(f'{SEED}:{fam}:{level}:{i}:demo{j}'))
                            demos.append(f'{dt} {dg}')
                        text = '\n\n'.join(demos + [text])
                    opts = [gold] + ds; r.shuffle(opts); g = opts.index(gold); pos[g] += 1
                    assert len(set(opts)) == 4 and opts[g] == gold
                    cue = text.rsplit('\n', 1)[-1] if '\n' in text else text
                    cue = cue if cue in ('Answer:', 'Output:', 'Next number:') else cue.split(' ')[-1]
                    fo.write(json.dumps(dict(id=f'{fam}-L{level}-{i}', family=fam, level=level, shots=shots, cue=cue, prompt=text, options=opts, gold=g)) + '\n'); total += 1
    print('items', total, 'gold positions', pos)


if __name__ == '__main__':
    main()
