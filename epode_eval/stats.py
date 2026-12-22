"""Uncertainty: bootstrap intervals for one model and paired intervals for the difference of two models on the same items."""
import random


def bootstrap_ci(marks, n=2000, seed=0, level=0.95):
    """marks: list of 0/1 (or floats). Returns (mean x 100, low, high) of a percentile bootstrap."""
    xs = [float(x) for x in marks if x is not None]
    if not xs: return None
    r = random.Random(seed); k = len(xs); ms = sorted(sum(xs[r.randrange(k)] for _ in range(k)) / k for _ in range(n))
    lo, hi = ms[int((1 - level) / 2 * n)], ms[int((1 + level) / 2 * n) - 1]
    return round(100 * sum(xs) / k, 2), round(100 * lo, 2), round(100 * hi, 2)


def paired_diff(a, b, n=2000, seed=0, level=0.95):
    """a, b: dicts item id -> 0/1 of two runs. Difference b - a in points on the shared items with a paired bootstrap interval.
    A change is real when the interval excludes 0."""
    ids = sorted(set(a) & set(b))
    if not ids: return None
    d = [float(b[i]) - float(a[i]) for i in ids]; r = random.Random(seed); k = len(d)
    ms = sorted(sum(d[r.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return dict(n=k, diff=round(100 * sum(d) / k, 2), low=round(100 * ms[int((1 - level) / 2 * n)], 2), high=round(100 * ms[int((1 + level) / 2 * n) - 1], 2))
