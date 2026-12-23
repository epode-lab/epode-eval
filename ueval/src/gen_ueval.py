#!/usr/bin/env python3
"""gen_ueval.py OUT_DIR [SEED]  -- Epode Understanding Eval (UEval) v1 generator (2026-12-05).

Goal: a dataset for the BASE model that measures understanding of natural language, conversation,
language continuity / coherence, human-like text, and true math / code capability; it must not depend on output format or on how much
data the model has seen, must have one deterministic answer that is certainly correct and easy to score, several difficulty levels,
and must separate checkpoints well.

Design: every item is a context plus 2-4 candidate continuations, exactly one of which is correct BY CONSTRUCTION; the model is scored
by comparing the log-probabilities it assigns to the candidates (lm-eval multiple_choice: acc / acc_norm). No generation, no answer
format, works for any base model, deterministic. Items are generated fresh with random names / numbers / objects (nothing to memorise),
except the two real-text families, which use only documents created after every flagship training cutoff (fresh_bpb_v1).

Families (L1 easiest .. L4 hardest; en + zh unless noted):
  entity   world-state tracking after transfers / swaps            people 2-5, moves 1-8, distractor sentences at L4
  logic    quantifiers, negation, "only", two-step rules           yes/no, answer balanced
  order    event order from before/after statements              events 3-6
  dialog   next agent turn that uses the right information        distance, similar entities, mid-dialogue changes
  persona  a later answer consistent with facts stated earlier    facts 2-5, filler turns 0-6
  cohere   real fresh text: true next sentence vs off-topic / repeated sentence   (fresh wiki en / zh)
  natural  real fresh text: true sentence vs word-order corruptions                 (fresh wiki en / zh)
  math     multi-step arithmetic word problems, near-miss distractors            steps 1-4
  code     output of a small generated Python program vs outputs of one-edit mutants (programs executed)   en only
Each item stores the structured world it was built from in 'meta' so verify_ueval.py can recompute the gold independently.
"""
import itertools, json, os, random, re, sys

N_PER = int(os.environ.get("UEVAL_N", "120"))          # items per (family, lang, level)
FRESH = os.environ.get("UEVAL_FRESH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fresh_src"))

EN_NAMES = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery", "Quinn", "Rowan", "Parker",
            "Drew", "Kai", "Robin", "Skyler", "Emery", "Reese", "Hayden", "Finley"]
ZH_NAMES = ["小林", "小周", "小陈", "小王", "小赵", "小吴", "小郑", "小孙", "小何", "小罗", "小高", "小梁", "小宋", "小唐", "小许", "小韩",
            "小冯", "小邓", "小曹", "小彭"]
COLORS_EN = ["red", "blue", "green", "yellow", "black", "white", "purple", "orange"]
COLORS_ZH = ["红", "蓝", "绿", "黄", "黑", "白", "紫", "橙"]
OBJ_EN = ["box", "bag", "cup", "book", "key", "ball"]
OBJ_ZH = ["盒子", "袋子", "杯子", "书", "钥匙", "球"]


def put(rows, fam, lang, lvl, ctx, choices, gold, meta):
    assert 0 <= gold < len(choices) and len(set(choices)) == len(choices), (fam, choices)
    rows.append(dict(id=f"{fam}-{lang}-L{lvl}-{len(rows):04d}", family=fam, lang=lang, level=lvl, context=ctx, choices=choices,
                     gold=gold, meta=meta))


def shuffle_gold(rng, choices, gold_text):
    c = list(choices); rng.shuffle(c); return c, c.index(gold_text)


# ---------------------------------------------------------------- entity tracking
def gen_entity(rng, lang, lvl):
    npeople, nmoves = {1: (2, 1), 2: (3, 3), 3: (4, 5), 4: (5, 8)}[lvl]
    names = rng.sample(EN_NAMES if lang == "en" else ZH_NAMES, npeople)
    ci = rng.sample(range(len(COLORS_EN)), npeople); obj = rng.randrange(len(OBJ_EN))
    hold = {names[i]: ci[i] for i in range(npeople)}          # person -> colour index of the item they hold (or None)
    col = (lambda k: COLORS_EN[k]) if lang == "en" else (lambda k: COLORS_ZH[k])
    o = OBJ_EN[obj] if lang == "en" else OBJ_ZH[obj]
    if lang == "en":
        sents = [", ".join(f"{n} has the {col(hold[n])} {o}" for n in names[:-1]) + f", and {names[-1]} has the {col(hold[names[-1]])} {o}."]
    else:
        sents = ["，".join(f"{n}拿着{col(hold[n])}{o}" for n in names) + "。"]
    moves = []
    for k in range(nmoves):
        holders = [n for n in names if hold[n] is not None]
        kind = rng.choice(["give", "swap"] if lvl >= 3 else ["give"])
        if kind == "swap" and len(holders) >= 2:
            a, b = rng.sample(holders, 2); hold[a], hold[b] = hold[b], hold[a]
            moves.append(("swap", a, b))
            sents.append(f"{a} and {b} swap their {o}s." if lang == "en" else f"{a}和{b}交换了手里的{o}。")
        else:
            a = rng.choice(holders); b = rng.choice([n for n in names if n != a])
            c = hold[a]
            if hold[b] is None:
                hold[b], hold[a] = c, None
            else:                                               # the receiver hands their own item back
                hold[a], hold[b] = hold[b], c
            moves.append(("give", a, b))
            back = hold[a] is not None
            if lang == "en":
                sents.append(f"{a} gives the {col(c)} {o} to {b}, and {b} hands their own {o} to {a}." if back else f"{a} gives the {col(c)} {o} to {b}.")
            else:
                sents.append(f"{a}把{col(c)}{o}给了{b}，{b}把自己的{o}递给了{a}。" if back else f"{a}把{col(c)}{o}给了{b}。")
        if lvl == 4 and rng.random() < 0.6:                     # distractor sentence that changes nothing
            x, y = rng.sample(names, 2)
            sents.append(f"{x} thinks about giving something to {y} but decides not to." if lang == "en" else f"{x}想把东西给{y}，但最后没有给。")
    q = rng.choice([n for n in names if hold[n] is not None]); qc = hold[q]
    ctx = " ".join(sents) if lang == "en" else "".join(sents)
    ctx += (f"\nQuestion: Who has the {col(qc)} {o} now?\nAnswer:" if lang == "en" else f"\n问：现在{col(qc)}{o}在谁手里？\n答：")
    others = [n for n in names if n != q]; rng.shuffle(others)
    opts = [q] + others[:3]
    choices = [(" " + n) if lang == "en" else n for n in opts]
    choices, g = shuffle_gold(rng, choices, (" " + q) if lang == "en" else q)
    return ctx, choices, g, dict(names=names, init=[ci[i] for i in range(npeople)], moves=moves, query_color=qc, answer=q)


# ---------------------------------------------------------------- logic
LOGIC_KIND_EN = ["cup", "plate", "bowl", "jar", "vase", "lamp"]
LOGIC_KIND_ZH = ["杯子", "盘子", "碗", "罐子", "花瓶", "台灯"]
LOGIC_PLACE_EN = ["top shelf", "left table", "back room", "red cabinet", "front window"]
LOGIC_PLACE_ZH = ["上层架子上", "左边桌子上", "后屋里", "红柜子里", "前窗边"]
# (adjective, attributive form, predicate form, negated predicate)
LOGIC_PROP_EN = [("blue", "blue", "blue", "not blue", "not blue"), ("new", "new", "new", "not new", "not new"),
                 ("cracked", "cracked", "cracked", "not cracked", "not cracked"), ("heavy", "heavy", "heavy", "not heavy", "not heavy")]
# (adjective, attributive, predicate, negated predicate, negated attributive)
LOGIC_PROP_ZH = [("蓝色", "蓝色的", "是蓝色的", "不是蓝色的", "不是蓝色的"), ("新", "新的", "是新的", "不是新的", "不新的"),
                 ("有裂纹", "有裂纹的", "有裂纹", "没有裂纹", "没有裂纹的"), ("很重", "很重的", "很重", "不重", "不重的")]
# v1.1: no descriptor that clashes with a property or place ('the old one' / 'new', 'the small one' / 'heavy' gave a lexical prior for No)
LOGIC_X_EN = ["the first one", "the tall one", "the round one", "the striped one"]
LOGIC_X_ZH = ["第一个", "高的那个", "圆的那个", "带条纹的那个"]


def gen_logic(rng, lang, lvl):
    """Yes/no question whose answer follows strictly from the stated facts about one object X of kind K. Variables: P (X is at the
    place), A, B (two properties). meta['cons'] holds the facts as constraints [("imp", (var, val), (var, val)) | ("is", (var, val))]
    so verify_ueval.py can model-check that exactly one answer is entailed. Answers balanced.
      L1 all / none on the place + X is there.                     L2 'only ... and every ...' + X inside / outside.
      L3 three rules, chain through A with both polarities (P->+-A, A->+-B, notA->-+B) so no single word decides.
      L4 contraposition / double negation, four variants (rule A->P or P->A; asked about P or A)."""
    E = lang == "en"; k = rng.randrange(6); pl = rng.randrange(5); a, b = rng.sample(range(4), 2); w = rng.randrange(4)
    K = LOGIC_KIND_EN[k] if E else LOGIC_KIND_ZH[k]; P = LOGIC_PLACE_EN[pl] if E else LOGIC_PLACE_ZH[pl]
    pa = (LOGIC_PROP_EN if E else LOGIC_PROP_ZH)[a]; pb = (LOGIC_PROP_EN if E else LOGIC_PROP_ZH)[b]
    X = LOGIC_X_EN[w] if E else LOGIC_X_ZH[w]; Xc = X[0].upper() + X[1:] if E else X
    yes = rng.random() < 0.5; T, F = True, False
    qA = f"Is {X} {pa[2]}?" if E else f"{X}{pa[2]}吗？"; qB = f"Is {X} {pb[2]}?" if E else f"{X}{pb[2]}吗？"
    qP = f"Is {X} on the {P}?" if E else f"{X}在{P}吗？"
    if lvl == 1:
        facts = [(f"All the {K}s on the {P} are {pa[2]}." if yes else f"None of the {K}s on the {P} are {pa[2]}.") if E else
                 (f"{P}的{K}都{pa[2]}。" if yes else f"{P}的{K}没有一个{pa[2]}。"),
                 f"{Xc} is one of the {K}s on the {P}." if E else f"{X}是{P}的一个{K}。"]
        cons = [("imp", ("P", T), ("A", yes)), ("is", ("P", T))]; q, query = qA, "A"
    elif lvl == 2:
        facts = [f"Only the {K}s on the {P} are {pa[2]}, and every {K} on the {P} is {pa[2]}." if E else
                 f"只有{P}的{K}才{pa[2]}，而且{P}的每个{K}都{pa[2]}。",
                 (f"{Xc} is a {K}. It is on the {P}." if yes else f"{Xc} is a {K}. It is not on the {P}.") if E else
                 (f"{X}是一个{K}，它在{P}。" if yes else f"{X}是一个{K}，它不在{P}。")]
        cons = [("imp", ("A", T), ("P", T)), ("imp", ("P", T), ("A", T)), ("is", ("P", yes))]; q, query = qA, "A"
    elif lvl == 3:
        p1 = rng.random() < 0.5; qq = yes if p1 else not yes
        r1 = (f"Every {K} on the {P} is {pa[2]}." if p1 else f"None of the {K}s on the {P} are {pa[2]}.") if E else \
             (f"{P}的每个{K}都{pa[2]}。" if p1 else f"{P}的{K}没有一个{pa[2]}。")
        r2 = (f"Every {pa[1]} {K} is {pb[2]}." if qq else f"No {pa[1]} {K} is {pb[2]}.") if E else \
             (f"凡是{pa[1]}{K}都{pb[2]}。" if qq else f"{pa[1]}{K}没有一个{pb[2]}。")
        r3 = (f"Every {K} that is {pa[3]} is {pb[2]}." if not qq else f"No {K} that is {pa[3]} is {pb[2]}.") if E else \
             (f"凡是{pa[4]}{K}都{pb[2]}。" if not qq else f"{pa[4]}{K}没有一个{pb[2]}。")
        facts = [r1, r2, r3]; rng.shuffle(facts)
        facts.append(f"{Xc} is a {K} on the {P}." if E else f"{X}是{P}的一个{K}。")
        cons = [("imp", ("P", T), ("A", p1)), ("imp", ("A", T), ("B", qq)), ("imp", ("A", F), ("B", not qq)), ("is", ("P", T))]
        q, query = qB, "B"
    else:
        v = rng.randrange(2) + (0 if yes else 2)
        ruleAP = f"Every {pa[1]} {K} is kept on the {P}." if E else f"凡是{pa[1]}{K}都放在{P}。"
        rulePA = f"Every {K} on the {P} is {pa[2]}." if E else f"{P}的每个{K}都{pa[2]}。"
        isK = f"{Xc} is a {K}." if E else f"{X}是一个{K}。"
        nt = (lambda s: f"It is not true that {X} {s}.") if E else (lambda s: f"说{X}{s}，这不是真的。")
        if v == 0:   facts = [ruleAP, isK, nt(f"is {pa[3]}" if E else pa[3])];           cons = [("imp", ("A", T), ("P", T)), ("is", ("A", T))]; q, query = qP, "P"
        elif v == 1: facts = [rulePA, isK, nt(f"is not on the {P}" if E else f"不在{P}")]; cons = [("imp", ("P", T), ("A", T)), ("is", ("P", T))]; q, query = qA, "A"
        elif v == 2: facts = [rulePA, isK, nt(f"is {pa[2]}" if E else pa[2])];           cons = [("imp", ("P", T), ("A", T)), ("is", ("A", F))]; q, query = qP, "P"
        else:        facts = [ruleAP, isK, nt(f"is on the {P}" if E else f"在{P}")];       cons = [("imp", ("A", T), ("P", T)), ("is", ("P", F))]; q, query = qA, "A"
    ctx = (" ".join(facts) + f"\nQuestion: {q}\nAnswer:") if E else ("".join(facts) + f"\n问：{q}\n答：")
    return ctx, ([" Yes", " No"] if E else ["是", "否"]), (0 if yes else 1), dict(cons=cons, query=query, answer=yes)


# ---------------------------------------------------------------- event order
ACTS_EN = [("cooked lunch", "cooking lunch"), ("read a book", "reading a book"), ("went running", "going running"),
           ("called a friend", "calling a friend"), ("washed the car", "washing the car"), ("bought groceries", "buying groceries"),
           ("watered the plants", "watering the plants"), ("wrote a letter", "writing a letter"), ("fixed the bike", "fixing the bike"),
           ("painted the fence", "painting the fence")]
ACTS_ZH = ["做午饭", "看书", "跑步", "给朋友打电话", "洗车", "买菜", "浇花", "写信", "修自行车", "刷篱笆"]


def gen_order(rng, lang, lvl):
    """n events of one day (n = 3..6) stated as before/after relations between neighbours in time, shown in shuffled order, so the
    total order is unique; L3/L4 add 1/2 redundant true relations between non-neighbours. The question asks for the first or last
    event (L1-2) or also the second / second to last (L3-4). meta: events in true order and the stated pairs (earlier, later)."""
    n = {1: 3, 2: 4, 3: 5, 4: 6}[lvl]
    idx = rng.sample(range(len(ACTS_EN)), n)
    E = lang == "en"; who = rng.choice(EN_NAMES if E else ZH_NAMES)
    past = lambda i: ACTS_EN[idx[i]][0]; ger = lambda i: ACTS_EN[idx[i]][1]; zh = lambda i: ACTS_ZH[idx[i]]
    pairs = [(i, i + 1) for i in range(n - 1)]
    if lvl >= 3: pairs += rng.sample([(i, j) for i in range(n) for j in range(i + 2, n)], lvl - 2)
    rel = []
    for i, j in pairs:
        if j - i > 1:
            rel.append(f"At some point after {ger(i)}, {who} {past(j)}." if E else f"{who}{zh(j)}的时间比{zh(i)}晚。")
        elif rng.random() < 0.5:
            rel.append(f"{who} {past(i)} before {ger(j)}." if E else f"{who}先{zh(i)}，后{zh(j)}。")
        else:
            rel.append(f"{who} {past(j)} after {ger(i)}." if E else f"{who}{zh(j)}是在{zh(i)}之后。")
    rng.shuffle(rel)
    qpos = rng.choice([0, n - 1] if lvl <= 2 else [0, 1, n - 2, n - 1])
    qword_en = {0: "first", 1: "second", n - 2: "second to last", n - 1: "last"}[qpos]
    qword_zh = {0: "最先", 1: "第二个", n - 2: "倒数第二个", n - 1: "最后"}[qpos]
    head = f"On Saturday, {who} did {n} things." if E else f"星期六，{who}做了{n}件事。"
    ctx = (head + " " + " ".join(rel) + f"\nQuestion: What did {who} do {qword_en}?\nAnswer: {who}") if E else \
          (head + "".join(rel) + f"\n问：{who}{qword_zh}做的事是什么？\n答：")
    acts = [(" " + past(i)) if E else zh(i) for i in range(n)]
    others = [x for x in acts if x != acts[qpos]]; rng.shuffle(others)
    choices, g = shuffle_gold(rng, [acts[qpos]] + others[:3], acts[qpos])
    return ctx, choices, g, dict(events=acts, pairs=pairs, qpos=qpos)


# ---------------------------------------------------------------- dialogue next turn
DIALOG_EN = dict(
    slot_kinds=[("table for {n}", "{n}"), ],
)
DAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAYS_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
TIMES = ["6 pm", "7 pm", "8 pm", "noon", "9 am", "10 am"]
TIMES_ZH = ["晚上六点", "晚上七点", "晚上八点", "中午", "上午九点", "上午十点"]


def gen_dialog(rng, lang, lvl):
    """Booking dialogue. The final customer question asks for one booking detail; the correct agent reply states the CURRENT value.
    Distractor replies state a value that also appears in the dialogue (an earlier value, the other booking's value) or the right value
    of a different detail. L1: one booking, asked right away. L2: two bookings (two names). L3: one change mid-dialogue.
    L4: two bookings, two changes, filler turns."""
    E = lang == "en"
    names = rng.sample(EN_NAMES if E else ZH_NAMES, 2)
    days = rng.sample(range(7), 4); times = rng.sample(range(6), 4); sizes = rng.sample(range(2, 9), 4)
    bk = {names[0]: dict(day=days[0], time=times[0], size=sizes[0]), names[1]: dict(day=days[1], time=times[1], size=sizes[1])}
    init = {k: dict(v) for k, v in bk.items()}; changes = []
    D = (lambda d: DAYS_EN[d]) if E else (lambda d: DAYS_ZH[d]); T = (lambda t: TIMES[t]) if E else (lambda t: TIMES_ZH[t])
    turns = []
    def cust(s): turns.append(("Customer: " if E else "顾客：") + s)
    def agent(s): turns.append(("Agent: " if E else "客服：") + s)
    who = names[0]; b = bk[who]
    cust(f"Hi, I'd like to book a table for {b['size']} on {D(b['day'])} at {T(b['time'])}, under the name {who}." if E else
         f"你好，我想订{D(b['day'])}{T(b['time'])}的位子，{b['size']}个人，名字是{who}。")
    agent("Sure, that's booked." if E else "好的，已经为您订好了。")
    if lvl in (2, 4):
        o = names[1]; ob = bk[o]
        cust(f"Also, my colleague {o} needs a table for {ob['size']} on {D(ob['day'])} at {T(ob['time'])}." if E else
             f"另外，我同事{o}要订{D(ob['day'])}{T(ob['time'])}的位子，{ob['size']}个人。")
        agent("No problem, both bookings are confirmed." if E else "没问题，两个预订都确认了。")
    old = dict(b)
    if lvl in (3, 4):
        field = rng.choice(["day", "time", "size"])
        newv = {"day": days[2], "time": times[2], "size": sizes[2]}[field]
        b[field] = newv; changes.append((who, field, newv))
        if field == "day": cust(f"Actually, could we move {who}'s booking to {D(newv)}? Same time." if E else f"其实能不能把{who}的预订改到{D(newv)}？时间不变。")
        elif field == "time": cust(f"Actually, could we change {who}'s booking to {T(newv)}? Same day." if E else f"其实能不能把{who}的预订改到{T(newv)}？日期不变。")
        else: cust(f"Actually, {who}'s group will be {newv} people instead." if E else f"其实{who}那桌改成{newv}个人。")
        agent("Done, I've updated it." if E else "好的，已经改好了。")
    if lvl == 4:
        FQ = [("Do you have parking nearby?", "Yes, there is a car park next door."), ("Is there a vegetarian menu?", "Yes, we have one."),
              ("Can we bring a cake?", "Of course, that's fine.")] if E else \
             [("附近有停车的地方吗？", "有的，旁边就有停车场。"), ("有素食菜单吗？", "有的。"), ("可以自带蛋糕吗？", "当然可以。")]
        for fq, fa in rng.sample(FQ, rng.randint(1, 3)):
            cust(fq); agent(fa)
        if rng.random() < 0.5:                     # second change on the other booking (distractor values)
            o = names[1]; bk[o]["time"] = times[3]; changes.append((o, "time", times[3]))
            cust(f"And please move {o}'s booking to {T(times[3])}." if E else f"还有，请把{o}的预订改到{T(times[3])}。")
            agent("Updated as well." if E else "也改好了。")
    # L3 always asks about the changed detail (the old value is then a competing value in the dialogue); L4 does so half the time
    ask = field if (lvl == 3 or (lvl == 4 and rng.random() < 0.5)) else rng.choice(["day", "time", "size"])
    cust({"day": f"Sorry, which day is {who}'s booking now?" if E else f"不好意思，{who}的预订现在是哪天？",
          "time": f"Sorry, what time is {who}'s booking now?" if E else f"不好意思，{who}的预订现在是几点？",
          "size": f"Sorry, how many people is {who}'s booking for now?" if E else f"不好意思，{who}的预订现在是几个人？"}[ask])
    ctx = "\n".join(turns) + ("\nAgent:" if E else "\n客服：")
    def say(field, v):
        if field == "day": return f" {who}'s booking is on {D(v)}." if E else f"{who}的预订是{D(v)}。"
        if field == "time": return f" {who}'s booking is at {T(v)}." if E else f"{who}的预订是{T(v)}。"
        return f" {who}'s booking is for {v} people." if E else f"{who}的预订是{v}个人。"
    gold = say(ask, b[ask])
    pool = {"day": [days[k] for k in range(4)], "time": [times[k] for k in range(4)], "size": [sizes[k] for k in range(4)]}[ask]
    seen = [old[ask], bk[names[1]][ask]] if lvl in (2, 3, 4) else []
    wrong = [v for v in seen + pool if v != b[ask]]
    wrong = list(dict.fromkeys(wrong))[:3]
    choices = [gold] + [say(ask, v) for v in wrong]
    choices, g = shuffle_gold(rng, choices, gold)
    return ctx, choices, g, dict(who=who, ask=ask, value=b[ask], init=init, changes=changes, other_mentioned=lvl in (2, 4))


# ---------------------------------------------------------------- persona consistency
PERSONA_EN = {
    "pet": dict(vals=["dog", "cat", "parrot", "rabbit", "turtle"], self="I have a {v}.", third="My neighbour has a {v}.",
                change="I used to have a {o}, but now I have a {v}.", q="What pet do you have?", a="I have a {v}."),
    "city": dict(vals=["Lisbon", "Osaka", "Denver", "Nairobi", "Oslo"], self="I live in {v}.", third="My sister lives in {v}.",
                 change="I used to live in {o}, but now I live in {v}.", q="Where do you live again?", a="I live in {v}."),
    "job": dict(vals=["nurse", "baker", "pilot", "teacher", "plumber"], self="I work as a {v}.", third="My cousin works as a {v}.",
                change="I used to work as a {o}, but now I work as a {v}.", q="What do you do for work?", a="I'm a {v}."),
    "sport": dict(vals=["tennis", "swimming", "chess", "cycling", "rowing"], self="My favourite sport is {v}.",
                  third="My friend's favourite sport is {v}.", change="My favourite sport used to be {o}, but now it's {v}.",
                  q="What's your favourite sport?", a="It's {v}."),
    "sibling": dict(vals=["two", "three", "four", "five", "six"], self="I have {v} brothers.", third="My colleague has {v} brothers.",
                    change=None, q="How many brothers do you have?", a="I have {v} brothers.")}
PERSONA_ZH = {
    "pet": dict(vals=["狗", "猫", "鹦鹉", "兔子", "乌龟"], self="我养了一只{v}。", third="我邻居养了一只{v}。",
                change="我以前养{o}，现在养的是{v}。", q="你养的是什么宠物？", a="我养的是{v}。"),
    "city": dict(vals=["杭州", "大连", "成都", "厦门", "西安"], self="我住在{v}。", third="我姐姐住在{v}。",
                 change="我以前住在{o}，现在住在{v}。", q="你现在住在哪儿来着？", a="我住在{v}。"),
    "job": dict(vals=["护士", "面包师", "飞行员", "老师", "水管工"], self="我的工作是{v}。", third="我表哥是{v}。",
                change="我以前是{o}，现在是{v}。", q="你是做什么工作的？", a="我是{v}。"),
    "sport": dict(vals=["网球", "游泳", "象棋", "骑车", "划船"], self="我最喜欢的运动是{v}。", third="我朋友最喜欢的运动是{v}。",
                  change="我以前最喜欢{o}，现在最喜欢{v}。", q="你最喜欢什么运动？", a="是{v}。"),
    "sibling": dict(vals=["两", "三", "四", "五", "六"], self="我有{v}个哥哥。", third="我同事有{v}个哥哥。",
                    change=None, q="你有几个哥哥？", a="我有{v}个哥哥。")}
FILLER_EN = [("Nice weather today.", "It really is."), ("Did you see the game last night?", "Only the second half."),
             ("I'm thinking about getting coffee.", "Good idea."), ("This place is busy.", "It always is on weekends."),
             ("Have you tried the new bakery?", "Not yet, but I want to."), ("The train was late again this morning.", "That happens a lot lately."),
             ("Do you like this song?", "It's not bad."), ("I finally finished that report.", "Congratulations!")]
FILLER_ZH = [("今天天气不错。", "是啊。"), ("昨晚的比赛你看了吗？", "只看了下半场。"), ("我想去买杯咖啡。", "好主意。"), ("这里人真多。", "周末一直这样。"),
             ("新开的面包店你去过吗？", "还没，挺想去的。"), ("今早地铁又晚点了。", "最近经常这样。"), ("你喜欢这首歌吗？", "还行。"),
             ("我终于把报告写完了。", "恭喜！")]


def gen_persona(rng, lang, lvl):
    """Speaker A introduces themself; later B asks A about one fact; gold = A's reply with A's CURRENT value. Distractors are the same
    reply with competing values that also occur in the dialogue, so copying any mentioned value is not enough:
      L1 2 facts, no competition (distractors = unmentioned values).   L2 3 facts + B states their own value for the asked fact, 2 filler pairs.
      L3 4 facts + B's value + a third person's value (A: 'my sister ...'), 4 filler pairs.
      L4 as L3 + A's former value ('I used to ..., but now ...'), 6 filler pairs."""
    E = lang == "en"; PD = PERSONA_EN if E else PERSONA_ZH; FIL = FILLER_EN if E else FILLER_ZH
    nf, nfill = {1: (2, 0), 2: (3, 2), 3: (4, 4), 4: (4, 6)}[lvl]
    keys = rng.sample(sorted(PD), nf)
    cand = [k for k in keys if lvl < 4 or PD[k]["change"]]
    if not cand: return None
    qk = rng.choice(cand); vals = {k: rng.choice(PD[k]["vals"]) for k in keys}
    others = [v for v in PD[qk]["vals"] if v != vals[qk]]; rng.shuffle(others)
    b_val = others[0] if lvl >= 2 else None; t_val = others[1] if lvl >= 3 else None; o_val = others[2] if lvl >= 4 else None
    sp = " " if E else ""; A, B = ("A: ", "B: ") if E else ("甲：", "乙：")
    intro = [PD[k]["change"].format(o=o_val, v=vals[k]) if (k == qk and o_val is not None) else PD[k]["self"].format(v=vals[k]) for k in keys]
    if t_val is not None: intro.insert(rng.randrange(len(intro) + 1), PD[qk]["third"].format(v=t_val))
    lines = [B + ("Tell me a bit about yourself." if E else "说说你自己吧。"), A + sp.join(intro)]
    if b_val is not None:
        lines += [B + ("Oh, nice. " if E else "挺好的。") + PD[qk]["self"].format(v=b_val), A + ("Cool!" if E else "真不错！")]
    for x, y in rng.sample(FIL, nfill): lines += [B + x, A + y]
    lines.append(B + PD[qk]["q"]); ctx = "\n".join(lines) + "\n" + A.rstrip()
    gold = sp + PD[qk]["a"].format(v=vals[qk])
    wrong = [x for x in (b_val, t_val, o_val) if x is not None]; wrong += [x for x in others if x not in wrong]
    choices, g = shuffle_gold(rng, [gold] + [sp + PD[qk]["a"].format(v=x) for x in wrong[:3]], gold)
    return ctx, choices, g, dict(fact=qk, value=vals[qk], b=b_val, third=t_val, old=o_val)


# ---------------------------------------------------------------- real fresh text (coherence / naturalness)
def sentences(text, lang):
    if lang == "en":
        s = re.split(r"(?<=[.!?])\s+(?=[A-Z])", re.sub(r"\s+", " ", text))
        return [x.strip() for x in s if 40 <= len(x.strip()) <= 260 and not re.search(r"[=|{}<>\[\]]", x)]
    s = re.split(r"(?<=[。！？])", re.sub(r"\s+", "", text))
    return [x.strip() for x in s if 15 <= len(x.strip()) <= 120 and not re.search(r"[=|{}<>\[\]]", x)]


def load_fresh(lang):
    f = os.path.join(FRESH, "en_wiki_new.jsonl" if lang == "en" else "zh_wiki_new.jsonl")
    docs = []
    for l in open(f):
        r = json.loads(l); ss = sentences(r["text"], lang)
        if len(ss) >= 6: docs.append((r["id"], ss))
    return docs


WORD_RE = re.compile(r"^[A-Za-z0-9]+$"); CJK_RE = re.compile(r"^[\u4e00-\u9fff]$")
STOP_EN = {"with", "from", "that", "this", "their", "which", "were", "have", "been", "also", "into", "after", "during", "about", "first",
           "other", "between", "under", "over", "united", "states", "national", "company", "station", "river", "church", "school",
           "season", "list", "film", "album", "song", "election", "series", "force", "people", "group", "party", "award", "team",
           "club", "band", "house", "park", "game", "battle", "history"}
_POOL = {}


def title_terms(did, lang):
    t = did.split(":", 1)[1]
    if lang == "en":
        return {w for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", t) if w.lower() not in STOP_EN}
    return {t[i:i + 2] for i in range(len(t) - 1) if CJK_RE.match(t[i]) and CJK_RE.match(t[i + 1])}


def overlap_feats(s, lang):
    return {w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in STOP_EN} if lang == "en" else \
           {s[i:i + 2] for i in range(len(s) - 1) if CJK_RE.match(s[i]) and CJK_RE.match(s[i + 1])}


def cohere_pool(lang, docs):
    """Sentences that name their own article's subject (contain a term of their document's title): a continuation that names another
    article's subject is certainly off-topic for a context whose document never mentions that term."""
    if lang not in _POOL:
        pool = []
        for di, (did, ss) in enumerate(docs):
            tt = title_terms(did, lang)
            for s in ss:
                hit = sorted(t for t in tt if t in s)
                if hit: pool.append((di, s, hit, overlap_feats(s, lang)))
        _POOL[lang] = pool
    return _POOL[lang]


def gen_cohere(rng, lang, lvl, docs):
    """gold = the true next sentence of a fresh document (created after every training cutoff). Distractors = 3 sentences of OTHER fresh
    articles that name their own article's subject (a title term of their document that never occurs in the gold document), so they are
    certainly off-topic. L1: 3 context sentences, random distractors. L2: 1 context sentence, random distractors. L3: 3 context
    sentences, the 3 distractors with the largest word (zh: character-bigram) overlap with the context out of 400 candidates. L4: 1
    context sentence, largest-overlap distractors. (v1 draft used verbatim repeats of the context as L3/L4 distractors; every model
    prefers a copy under log-likelihood (flagship 10000: 0 %), so that measured copying, not coherence; removed.)"""
    di = rng.randrange(len(docs)); did, ss = docs[di]
    nctx = 3 if lvl in (1, 3) else 1
    i = rng.randrange(nctx, len(ss)); ctxs = ss[i - nctx:i]; gold = ss[i]
    doc_text = " ".join(ss)
    pool = cohere_pool(lang, docs)
    tol = max(20, len(gold) // 3)
    cand = []
    for _ in range(400 if lvl >= 3 else 60):
        dj, s, hit, fe = pool[rng.randrange(len(pool))]
        if dj == di or abs(len(s) - len(gold)) > tol or any(t in doc_text for t in hit) or dj in [c[0] for c in cand]: continue
        cand.append((dj, s, hit, fe))
    if len(cand) < 3: return None
    if lvl >= 3:
        cf = overlap_feats(" ".join(ctxs), lang)
        cand.sort(key=lambda c: -len(c[3] & cf))
        dis = cand[:3]
    else:
        dis = rng.sample(cand, 3)
    sep = " " if lang == "en" else ""
    choices = [sep + gold] + [sep + d[1] for d in dis]
    if len(set(choices)) < len(choices): return None
    choices, g = shuffle_gold(rng, choices, sep + gold)
    return sep.join(ctxs), choices, g, dict(doc=did, pos=i, distractors=[dict(doc=docs[d[0]][0], terms=d[2]) for d in dis])


FW_EN = {"the", "a", "an", "of", "in", "on", "at", "by", "for", "with", "from", "into", "onto", "and", "or", "than", "its", "their",
         "his", "her", "this", "these", "those"}
NB_EXCL_EN = {"all", "both", "half", "such", "quite", "rather", "what", "many", "not", "also", "only", "just", "even", "still", "then",
              "now", "there", "here", "so", "very", "too", "ever", "never", "else"}


def safe_swap(t, j, k, lang):
    """A swap of tokens j and k that certainly breaks the sentence: en = at least one determiner / preposition / 'and' / 'or' / possessive
    and the other token a plain word that is not an adverb or predeterminer (those can move legally: 'half the' / 'the half');
    zh = one of the two characters is 的 and the other a CJK character (adjacent character swaps without 的 can form another
    valid word, e.g. 互相 -> 相互)."""
    x, y = t[j], t[k]
    if x == y: return False
    if lang == "en":
        if not (WORD_RE.match(x) and WORD_RE.match(y)): return False
        lx, ly = x.lower(), y.lower()
        if lx not in FW_EN and ly not in FW_EN: return False
        for o in (lx, ly):
            if o not in FW_EN and (o in NB_EXCL_EN or o.endswith("ly")): return False
        return True
    return ("的" in (x, y)) and bool(CJK_RE.match(x)) and bool(CJK_RE.match(y))


def corrupt(rng, sent, lang, lvl):
    toks = sent.split(" ") if lang == "en" else list(sent)
    n = len(toks); core = list(range(1, n - 1))
    if len(core) < 6: return None
    t = list(toks)
    if lvl == 1:      # shuffle about half of the inner tokens
        k = sorted(rng.sample(core, max(4, len(core) // 2))); vals = [t[j] for j in k]; rng.shuffle(vals)
        for j, v in zip(k, vals): t[j] = v
    elif lvl == 2:    # rotate three inner tokens
        k = sorted(rng.sample(core, 3)); vals = [t[j] for j in k]; vals = vals[1:] + vals[:1]
        for j, v in zip(k, vals): t[j] = v
    else:             # L3: swap two tokens two apart; L4: swap one adjacent pair; both only at certainly-ungrammatical sites
        d = 2 if lvl == 3 else 1
        sites = [j for j in range(1, n - 1 - d) if safe_swap(t, j, j + d, lang)]
        if not sites: return None
        j = rng.choice(sites); t[j], t[j + d] = t[j + d], t[j]
    out = " ".join(t) if lang == "en" else "".join(t)
    return out if out != sent else None


def gen_natural(rng, lang, lvl, docs):
    """context = the sentence before; gold = the true sentence; 2 distractors = the same sentence with a word-order corruption of the
    level's strength (L1 heavy shuffle .. L4 one adjacent swap). Same words, same length, so only fluency decides."""
    for _ in range(50):
        did, ss = docs[rng.randrange(len(docs))]
        i = rng.randrange(1, len(ss)); gold = ss[i]
        d = [corrupt(rng, gold, lang, lvl) for _ in range(4)]
        d = [x for x in dict.fromkeys(d) if x and x != gold][:2]
        if len(d) == 2: break
    else:
        return None
    sep = " " if lang == "en" else ""
    choices, g = shuffle_gold(rng, [sep + gold] + [sep + x for x in d], sep + gold)
    return ss[i - 1], choices, g, dict(doc=did, pos=i)


# ---------------------------------------------------------------- math
def gen_math(rng, lang, lvl):
    """Multi-step word problem, steps = level. Distractors are typical slips: the last step forgotten, the last operation inverted,
    and an off-by-a-little answer; all distinct from the gold and positive."""
    E = lang == "en"
    while True:
        start = rng.randint(20, 90); steps = []; v = start; inter = [v]; ok = True
        for op in rng.sample(["add", "sub", "mul", "div", "add2"], lvl):
            if op == "add":
                x = rng.randint(5, 40); v += x
            elif op == "add2":
                x = (rng.randint(2, 6), rng.randint(3, 9)); v += x[0] * x[1]
            elif op == "sub":
                if v <= 8: ok = False; break
                x = rng.randint(3, v - 2); v -= x
            elif op == "mul":
                x = rng.randint(2, 4); v *= x
            else:
                ds = [d for d in (2, 3, 4, 5) if v % d == 0]
                if not ds: ok = False; break
                x = rng.choice(ds); v //= x
            steps.append((op, x)); inter.append(v)
        if ok and 0 < v < 2000: break
    if E:
        item = rng.choice(["apples", "books", "coins", "stickers", "marbles"]); who = rng.choice(EN_NAMES)
        txt = [f"{who} has {start} {item}."]
    else:
        item, mw = rng.choice([("苹果", "个"), ("书", "本"), ("硬币", "枚"), ("贴纸", "张"), ("弹珠", "颗")]); who = rng.choice(ZH_NAMES)
        txt = [f"{who}有{start}{mw}{item}。"]
    for op, x in steps:
        if op == "add": txt.append(f"Then {who} gets {x} more." if E else f"然后{who}又得到{x}{mw}。")
        elif op == "add2": txt.append(f"Then {who} gets {x[0]} packs with {x[1]} in each pack." if E else f"然后{who}又得到{x[0]}包，每包{x[1]}{mw}。")
        elif op == "sub": txt.append(f"Then {who} gives away {x}." if E else f"然后{who}送出去{x}{mw}。")
        elif op == "mul": txt.append(f"Then the amount becomes {x} times as large." if E else f"然后数量变成原来的{x}倍。")
        else: txt.append(f"Then {who} splits them equally into {x} groups and keeps one group." if E else f"然后{who}把它们平均分成{x}份，只留下一份。")
    ctx = (" ".join(txt) + f"\nQuestion: How many {item} does {who} have now?\nAnswer:") if E else ("".join(txt) + f"\n问：{who}现在有多少{mw}{item}？\n答：")
    op, x = steps[-1]; prev = inter[-2]
    if op == "add": alt = prev - x
    elif op == "add2": alt = prev + x[0] + x[1]
    elif op == "sub": alt = prev + x
    elif op == "mul": alt = prev + x
    else: alt = prev * x
    wrong = []
    for w in (prev, alt, v + rng.choice([1, -1, 10, -10])):
        if w > 0 and w != v and w not in wrong: wrong.append(w)
    while len(wrong) < 3:
        c = v + rng.choice([2, -2, 5, -5, 11, -11])
        if c > 0 and c != v and c not in wrong: wrong.append(c)
    sp = " " if E else ""
    choices, g = shuffle_gold(rng, [f"{sp}{v}"] + [f"{sp}{w}" for w in wrong[:3]], f"{sp}{v}")
    return ctx, choices, g, dict(start=start, steps=[(o, list(x) if isinstance(x, tuple) else x) for o, x in steps], answer=v)


# ---------------------------------------------------------------- code output
def run(src):
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {"__builtins__": {"print": print, "range": range, "len": len, "sum": sum, "max": max, "min": min, "sorted": sorted,
                                    "abs": abs, "list": list, "str": str, "int": int, "enumerate": enumerate}})
    return buf.getvalue().strip()


def gen_code(rng, lvl):
    a, b, c = rng.randint(2, 9), rng.randint(2, 9), rng.randint(1, 6)
    if lvl == 1:
        src = f"x = {a}\ny = x * {b} - {c}\nprint(y)"
        muts = [src.replace(f"- {c}", f"+ {c}"), src.replace(f"x * {b}", f"x + {b}"), src.replace("print(y)", "print(x)")]
    elif lvl == 2:
        n = rng.randint(4, 8); s0 = rng.randint(0, 2)   # v1.1: start value and range start vary (v1.0 had only 40 distinct programs)
        src = f"total = {c}\nfor i in range({s0}, {n}):\n    total += i * {b}\nprint(total)"
        muts = [src.replace(f"range({s0}, {n})", f"range({s0}, {n + 1})"), src.replace(f"range({s0}, {n})", f"range({s0 + 1}, {n})"),
                src.replace(f"i * {b}", f"i + {b}"), src.replace(f"total = {c}\n", "total = 0\n")]
    elif lvl == 3:
        xs = [rng.randint(1, 20) for _ in range(rng.randint(6, 9))]; t = rng.randint(6, 14)
        src = f"nums = {xs}\ncount = 0\nfor n in nums:\n    if n > {t}:\n        count += n % {b}\nprint(count)"
        muts = [src.replace(f"n > {t}", f"n >= {t}"), src.replace(f"n % {b}", f"n // {b}"), src.replace(f"n > {t}", f"n < {t}")]
    else:
        words = rng.sample(["apple", "kiwi", "banana", "cherry", "fig", "grape", "melon", "peach", "plum", "lemon"], 5)
        ch = rng.choice("aeiou")
        src = (f"words = {words}\nresult = []\nfor i, w in enumerate(words):\n    if '{ch}' in w and i % 2 == 0:\n"
               f"        result.append(len(w))\n    else:\n        result.append(-1)\nprint(sum(result))")
        muts = [src.replace("i % 2 == 0", "i % 2 == 1"), src.replace("result.append(-1)", "result.append(0)"),
                src.replace(f"'{ch}' in w and", f"'{ch}' in w or")]
    gold = run(src); outs = []
    for m in muts:
        try:
            o = run(m)
        except Exception:
            continue
        if o != gold and o not in outs: outs.append(o)
    if len(outs) < 2: return None
    ctx = f"```python\n{src}\n```\nThe program prints:"
    choices, g = shuffle_gold(rng, [f" {gold}"] + [f" {o}" for o in outs[:3]], f" {gold}")
    return ctx, choices, g, dict(src=src, answer=gold)


# ---------------------------------------------------------------- main
FEWSHOT = ("entity", "logic", "order", "math", "code")   # v1.1: 2 solved demos of the same family / language / level before the item
NSHOT, NPOOL = 2, 24


def gen_one(fam, rng, lang, lvl, fresh):
    if fam == "entity": return gen_entity(rng, lang, lvl)
    if fam == "logic": return gen_logic(rng, lang, lvl)
    if fam == "order": return gen_order(rng, lang, lvl)
    if fam == "dialog": return gen_dialog(rng, lang, lvl)
    if fam == "persona": return gen_persona(rng, lang, lvl)
    if fam == "cohere": return gen_cohere(rng, lang, lvl, fresh[lang])
    if fam == "natural": return gen_natural(rng, lang, lvl, fresh[lang])
    if fam == "math": return gen_math(rng, lang, lvl)
    return gen_code(rng, lvl)


def main():
    """v1.1 (12-05 13:50 UTC): zero-shot items of the reasoning families were dominated by a copy prior under log-likelihood scoring
    (kanana-1.5, GSM8K 68 %, chose the number already in the text / the value before the last step in 429 of 960 math items -> math
    score 0; entity: the first holder). Each item of entity / logic / order / math / code now starts with 2 solved demos of the same
    cell, drawn from a separate pool (own RNG per cell, never a test item); logic demos are one Yes and one No. dialog / persona /
    cohere / natural stay zero-shot (plain continuation). meta.prefix_len / meta.demos let verify_ueval.py check every demo too."""
    OUT = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261205
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED); rows = []
    fresh = {l: load_fresh(l) for l in ("en", "zh")}
    plan = []
    for fam in ("entity", "logic", "order", "dialog", "persona", "cohere", "natural", "math"):
        for lang in ("en", "zh"):
            for lvl in (1, 2, 3, 4): plan.append((fam, lang, lvl))
    for lvl in (1, 2, 3, 4): plan.append(("code", "en", lvl))
    for fam, lang, lvl in plan:
        made, tries, seen, cell = 0, 0, set(), []
        while made < N_PER and tries < N_PER * 40:
            tries += 1
            r = gen_one(fam, rng, lang, lvl, fresh)
            if r is None: continue
            ctx, choices, g, meta = r
            if ctx in seen: continue          # v1.1: one item per distinct question (v1.0 allowed the same question with another choice order)
            seen.add(ctx); cell.append(r); made += 1
        if fam in FEWSHOT:
            drng = random.Random(f"ueval-demo-{SEED}-{fam}-{lang}-{lvl}")
            tests = {c[0] for c in cell}; pool = []
            for _ in range(NPOOL * 50):
                if len(pool) >= NPOOL: break
                d = gen_one(fam, drng, lang, lvl, fresh)
                if d is None or d[0] in tests or d[0] in [x[0] for x in pool]: continue
                pool.append(d)
            ys = [d for d in pool if d[3].get("answer") is True]; ns = [d for d in pool if d[3].get("answer") is False]
            for k, (ctx, choices, g, meta) in enumerate(cell):
                if fam == "logic":
                    demos = [ys[k % len(ys)], ns[k % len(ns)]]
                    if k % 2: demos = demos[::-1]
                else:
                    demos = [pool[(2 * k) % len(pool)], pool[(2 * k + 1) % len(pool)]]
                prefix = "".join(d[0] + d[1][d[2]] + "\n\n" for d in demos)
                meta = dict(meta, prefix_len=len(prefix), demos=[dict(context=d[0], choices=d[1], gold=d[2], meta=d[3]) for d in demos])
                put(rows, fam, lang, lvl, prefix + ctx, choices, g, meta)
        else:
            for ctx, choices, g, meta in cell: put(rows, fam, lang, lvl, ctx, choices, g, meta)
        print(fam, lang, lvl, made, "items", flush=True)
    with open(os.path.join(OUT, "ueval_v1.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TOTAL", len(rows))


if __name__ == "__main__":
    main()
