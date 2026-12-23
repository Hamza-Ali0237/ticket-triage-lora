"""System C: TF-IDF features with one logistic regression for product and one for issue.

python -m ticket_triage.baseline --data ../ticket-data/prepared --out results/C

The regularization strength is picked per head on the validation split. The test split is
used once, for the final scores.
"""

import argparse
import time
from collections import Counter
from importlib.metadata import version

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ticket_triage.prompts import clip
from ticket_triage.results import read_jsonl, save, subset_ids

GRID = [0.3, 1.0, 3.0, 10.0]


def fit_head(x_train, y_train, x_val, y_val):
    best = None
    for c in GRID:
        model = LogisticRegression(C=c, max_iter=3000).fit(x_train, y_train)
        acc = float((model.predict(x_val) == y_val).mean())
        print(f"  C={c} validation accuracy {acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, c, model)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--majority-out", help="also score always predicting the most common labels")
    args = ap.parse_args()
    train, val, test = (read_jsonl(f"{args.data}/{n}.jsonl") for n in ("train", "val", "test"))

    start = time.time()
    # same clipped text the language models get
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vec.fit_transform(clip(r["text"]) for r in train)
    x_val = vec.transform(clip(r["text"]) for r in val)
    x_test = vec.transform(clip(r["text"]) for r in test)

    preds, chosen = {}, {}
    for head in ("product", "issue"):
        print(head)
        acc, c, model = fit_head(x_train, [r[head] for r in train], x_val, [r[head] for r in val])
        preds[head] = model.predict(x_test)
        chosen[head] = {"C": c, "validation_accuracy": acc}
    rows = [
        {**r, "pred": {"product": str(p), "issue": str(i)}}
        for r, p, i in zip(test, preds["product"], preds["issue"], strict=True)
    ]
    extra = {
        "system": "C",
        "train_rows": len(train),
        "features": x_train.shape[1],
        "chosen": chosen,
        "seconds": round(time.time() - start, 1),
        "scikit_learn": version("scikit-learn"),
    }
    metrics = save(args.out, rows, extra, subset_ids())
    print(metrics["test"])

    if args.majority_out:
        top = {h: Counter(r[h] for r in train).most_common(1)[0][0] for h in ("product", "issue")}
        save(args.majority_out, [{**r, "pred": top} for r in test], {"system": "majority"}, subset_ids())


if __name__ == "__main__":
    main()
