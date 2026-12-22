"""Paired comparison of two systems on the examples both answered.

python -m ticket_triage.compare results/D results/C --out results/D_vs_C.json
"""

import argparse
import json
from pathlib import Path

from ticket_triage.metrics import bootstrap_diff, correct_both, mcnemar_exact, proportion
from ticket_triage.results import provenance, read_jsonl, subset_ids

MARGIN = 0.02  # smallest difference worth a fine-tune, fixed in EVAL_PLAN.md


def verdict(diff, low, high):
    if diff >= MARGIN and low > 0:
        return "win"
    if high < 0:
        return "loss"
    return "tie"


def compare(rows_a, rows_b, ids=None):
    a = {r["id"]: r for r in rows_a}
    b = {r["id"]: r for r in rows_b}
    wanted = set(ids) if ids else set(a) | set(b)
    missing = wanted - (set(a) & set(b))
    if missing:
        raise SystemExit(f"{len(missing)} examples are missing from one of the two runs")
    keys = sorted(wanted)
    if any(a[k]["product"] != b[k]["product"] or a[k]["issue"] != b[k]["issue"] for k in keys):
        raise SystemExit("the two runs disagree on the correct labels")
    ok_a = [correct_both(a[k]) for k in keys]
    ok_b = [correct_both(b[k]) for k in keys]
    only_a = sum(x and not y for x, y in zip(ok_a, ok_b, strict=True))
    only_b = sum(y and not x for x, y in zip(ok_a, ok_b, strict=True))
    diff = (sum(ok_a) - sum(ok_b)) / len(keys)
    low, high = bootstrap_diff(ok_a, ok_b)
    return {
        "metric": "both_exact",
        "a": proportion(sum(ok_a), len(keys)),
        "b": proportion(sum(ok_b), len(keys)),
        "difference": diff,
        "bootstrap_ci95": [low, high],
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "mcnemar_p": mcnemar_exact(only_a, only_b),
        "verdict_for_a": verdict(diff, low, high),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--subset", action="store_true", help="only the served-model subset")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = [read_jsonl(f"{d}/predictions.jsonl") for d in (args.a, args.b)]
    result = compare(*rows, ids=subset_ids() if args.subset else None)
    names = {"a_system": Path(args.a).name, "b_system": Path(args.b).name}
    result = {**names, **result, "provenance": provenance()}
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
