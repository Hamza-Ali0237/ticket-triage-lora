"""Intervals, scores and paired tests."""

from math import comb, sqrt

import numpy as np


def wilson(k, n, z=1.959964):
    """95 percent Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    # at the ends the formula is exactly 0 or 1, rounding leaves it a hair off
    return (0.0 if k == 0 else mid - half), (1.0 if k == n else mid + half)


def proportion(k, n):
    return {"count": int(k), "n": int(n), "rate": k / n if n else 0.0, "ci95": list(wilson(k, n))}


def macro_f1(gold, pred, labels):
    """Mean F1 over the labels that occur in gold. A missing or unknown prediction is just wrong."""
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
        support = sum(g == label for g in gold)
        if support == 0:
            continue
        predicted = sum(p == label for p in pred)
        scores.append(2 * tp / (support + predicted))
    return sum(scores) / len(scores) if scores else 0.0


def score(rows, products, issues):
    """rows: dicts with product, issue and pred ({"product", "issue"} or None if not valid)."""
    n = len(rows)
    pred_p = [r["pred"]["product"] if r["pred"] else None for r in rows]
    pred_i = [r["pred"]["issue"] if r["pred"] else None for r in rows]
    gold_p = [r["product"] for r in rows]
    gold_i = [r["issue"] for r in rows]
    ok_p = [g == p for g, p in zip(gold_p, pred_p, strict=True)]
    ok_i = [g == p for g, p in zip(gold_i, pred_i, strict=True)]
    return {
        "n": n,
        "valid_json": proportion(sum(r["pred"] is not None for r in rows), n),
        "product_exact": proportion(sum(ok_p), n),
        "issue_exact": proportion(sum(ok_i), n),
        "both_exact": proportion(sum(a and b for a, b in zip(ok_p, ok_i, strict=True)), n),
        "product_macro_f1": macro_f1(gold_p, pred_p, products),
        "issue_macro_f1": macro_f1(gold_i, pred_i, issues),
    }


def correct_both(row):
    p = row["pred"]
    return bool(p) and p["product"] == row["product"] and p["issue"] == row["issue"]


def mcnemar_exact(only_a, only_b):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def bootstrap_diff(a, b, resamples=10000, seed=13):
    """95 percent paired bootstrap interval for mean(a) - mean(b)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    # resampling paired differences is the same as drawing counts of -1, 0 and +1
    values, counts = np.unique(d, return_counts=True)
    draws = rng.multinomial(len(d), counts / len(d), size=resamples)
    means = draws @ values / len(d)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
