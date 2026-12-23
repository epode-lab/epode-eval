"""lm-eval process_results for UEval v1.2 (2026-12-05; whole-string scoring, see build_tasks.py). Per item, from the log-likelihood of every choice:
  acc       argmax log-likelihood is the gold choice (lm-eval's acc)
  acc_norm  argmax log-likelihood per character (lm-eval's acc_norm)
  p_gold    probability of the gold choice after a softmax over the choices' log-likelihoods: a continuous score that moves
            before accuracy flips, so small checkpoint-to-checkpoint changes show up (chance = 1 / number of choices)."""
import json, math, os

LOG = os.environ.get("UEVAL_LOG")   # per-item log-likelihoods (one JSON line per item and variant) for post-hoc calibrated scores


def _log(doc, lls, variant):
    if LOG:
        with open(LOG, "a") as f:
            f.write(json.dumps(dict(id=doc["id"], v=variant, lls=lls, gold=int(doc["gold"]))) + "\n")


def process_results_blind(doc, results):
    return _score(doc, results, "blind")


def process_results(doc, results):
    return _score(doc, results, "main")


def _score(doc, results, variant):
    # v1.2: requests are ("", context + choice_i) plus, when the context is not empty, ("", context) last; choice log-likelihood =
    # ll(context + choice) - ll(context), each string tokenised as a whole (no split at a token boundary that may not exist)
    full = [r[0] for r in results]; ctx = doc["context"] if variant == "main" else doc["blind"]
    ch = doc["choices"]; k = len(ch)
    base = full[k] if ctx else 0.0
    lls = [x - base for x in full[:k]]; _log(doc, lls, variant)
    g = int(doc["gold"])
    m = max(lls); z = sum(math.exp(x - m) for x in lls)
    norm = [ll / max(1, len(c)) for ll, c in zip(lls, ch)]
    return {"acc": float(max(range(len(lls)), key=lambda i: lls[i]) == g),
            "acc_norm": float(max(range(len(norm)), key=lambda i: norm[i]) == g),
            "p_gold": math.exp(lls[g] - m) / z}
