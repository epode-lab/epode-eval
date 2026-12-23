"""Reading evaluation reports (epode.eval.result/1): tables of one or more runs, and the paired comparison of two runs.

    epode-eval report DIR [DIR ...] [--out REPORT.md]
    epode-eval compare DIR_A DIR_B [--out COMPARE.md]

A run is a directory with scores.json (and samples.jsonl for compare). A task that is not complete is shown with its status instead of
being read as a result; a report without a schema field predates the outcome accounting and is marked as such."""
import argparse, json, os, sys
from .stats import paired_diff

SHOWN = ("correct", "wrong", "refused", "empty", "timeout", "server_error", "scorer_error")


def load(d):
    p = os.path.join(d, "scores.json") if os.path.isdir(d) else d
    with open(p) as f: rep = json.load(f)
    rep.setdefault("_dir", os.path.dirname(os.path.abspath(p)))
    return rep


def _label(rep):
    return f"{rep.get('model') or '?'} ({os.path.basename(rep['_dir'].rstrip('/'))})"


def _cell(rep, task):
    t = (rep.get("tasks") or {}).get(task)
    if t is None:
        v = rep.get(task)
        return "—" if v is None else f"{v} (no outcome record)"
    v = (t.get("metrics") or {}).get(task)
    if t["status"] != "complete":
        return f"{t['status']}" + (f" ({v})" if v is not None else "")
    ci = t.get("ci95")
    return f"{v}" + (f" [{ci[0]}, {ci[1]}]" if ci else "")


def report(reps):
    """Markdown: one table of scores (tasks x runs), one of statuses and outcomes per run."""
    tasks = []
    for r in reps:
        for t in (r.get("args") or {}).get("tasks") or list(r.get("tasks") or {}):
            if t not in tasks: tasks.append(t)
    out = ["# Evaluation report", ""]
    for r in reps:
        cls = r.get("result_class", "unknown") if r.get("schema") else "no schema: from before the outcome accounting"
        out.append(f"- **{_label(r)}**: status {r.get('status', '?')}, {cls}, harness {(r.get('harness') or {}).get('version', '?')}, "
                   f"limit {r.get('limit', 0) or 'none'}, finished {r.get('finished') or r.get('created') or '?'}")
    out += ["", "## Scores", "", "Score and 95 % interval; a task that is not complete shows its status (and, in brackets, its diagnostic number).", "",
            "| Task | " + " | ".join(_label(r) for r in reps) + " |", "|---|" + "---|" * len(reps)]
    out += [f"| {t} | " + " | ".join(_cell(r, t) for r in reps) + " |" for t in tasks]
    for r in reps:
        out += ["", f"## Outcomes: {_label(r)}", "", "| Task | Status | n | " + " | ".join(SHOWN) + " | Problems |", "|---|---|--:|" + "--:|" * len(SHOWN) + "---|"]
        for t in tasks:
            e = (r.get("tasks") or {}).get(t)
            if e is None: continue
            o = e.get("outcomes") or {}
            out.append(f"| {t} | {e['status']} | {e.get('n', 0)} | " + " | ".join(str(o.get(k, 0)) for k in SHOWN) + " | " + "; ".join(e.get("problems") or []).replace("|", "/") + " |")
    return "\n".join(out) + "\n"


def marks(d):
    """{task: {item index: 0/1}} from a run's samples.jsonl; items without a mark are left out."""
    by = {}
    for line in open(os.path.join(d, "samples.jsonl")):
        if not line.strip(): continue
        r = json.loads(line)
        if r.get("ok") is None or isinstance(r.get("ok"), list): continue
        by.setdefault(r["task"], {})[r["i"]] = 1.0 if r["ok"] else 0.0
    return by


def compare(a_dir, b_dir):
    """(Markdown, rows): per task present in both runs, B - A in points on the shared items with a paired 95 % interval."""
    ra, rb = load(a_dir), load(b_dir); ma, mb = marks(ra["_dir"]), marks(rb["_dir"])
    rows = []
    for t in [t for t in ma if t in mb]:
        d = paired_diff(ma[t], mb[t])
        if d is None: continue
        sa = (ra.get("tasks") or {}).get(t, {}).get("status"); sb = (rb.get("tasks") or {}).get(t, {}).get("status")
        real = d["low"] > 0 or d["high"] < 0
        rows.append(dict(task=t, n=d["n"], diff=d["diff"], low=d["low"], high=d["high"], real=real, complete=sa == "complete" and sb == "complete"))
    out = [f"# {_label(rb)} against {_label(ra)}", "", "Difference B − A in points on the items both runs marked, with a paired bootstrap 95 % "
           "interval. A change is real when the interval excludes 0. Rows marked * compare tasks that are not complete in both runs.", "",
           "| Task | Items | B − A | 95 % interval | Real |", "|---|--:|--:|---|---|"]
    out += [f"| {r['task']}{'' if r['complete'] else ' *'} | {r['n']} | {r['diff']:+.2f} | [{r['low']:+.2f}, {r['high']:+.2f}] | {'yes' if r['real'] else 'no'} |" for r in rows]
    return "\n".join(out) + "\n", rows


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="epode-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="tables of one or more runs"); r.add_argument("runs", nargs="+"); r.add_argument("--out")
    c = sub.add_parser("compare", help="paired comparison of two runs"); c.add_argument("a"); c.add_argument("b"); c.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        text = report([load(d) for d in a.runs]) if a.cmd == "report" else compare(a.a, a.b)[0]
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr); return 1
    if a.out:
        with open(a.out, "w") as f: f.write(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
