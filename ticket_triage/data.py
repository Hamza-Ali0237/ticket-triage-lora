"""Build the splits from the CFPB narrative archive, and export them as JSON lines.

python -m ticket_triage.data build  --raw ../ticket-data/raw --stats ../ticket-data/stats.json
python -m ticket_triage.data export --raw ../ticket-data/raw --out ../ticket-data/prepared

build writes splits.json (identifiers only) and prompts/labels.json. export rebuilds the
text files from those two, so the narratives never need to live in the repository.
"""

import argparse
import csv
import glob
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from ticket_triage.prompts import MAX_CHARS, PROMPTS, ROOT, clip

SEED = 13
# the product and issue form in use from 24 August 2023 up to the end of the archive
WINDOW = ("2023-09-01", "2026-08-14")
SIZES = {"test": 4000, "val": 1000, "train": 20000}
SUBSET = 500
POOL = 30000
ISSUE_COVERAGE = 0.95
NEAR_DUP = 0.8

PRODUCTS = {
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Debt collection": "Debt collection",
    "Checking or savings account": "Checking or savings account",
    "Credit card": "Credit card",
    "Money transfer, virtual currency, or money service": "Money transfer or virtual currency",
    "Mortgage": "Mortgage",
    "Student loan": "Student loan",
    "Vehicle loan or lease": "Vehicle loan or lease",
    "Payday loan, title loan, personal loan, or advance loan": "Payday, title or personal loan",
    "Prepaid card": "Prepaid card",
    "Debt or credit management": "Debt or credit management",
}

# the same issue worded differently on different product forms
ISSUES = {
    "Closing your account": "Closing an account",
    "Trouble using the card": "Trouble using your card",
    "Problem with a company's investigation into an existing issue": (
        "Problem with a company's investigation into an existing problem"
    ),
}


def merge_issue(issue):
    return ISSUES.get(issue, issue)


def normalize(text):
    """Lowercase, drop redaction marks, digits and punctuation, collapse spaces."""
    text = re.sub(r"x{2,}", " ", text.lower())
    return " ".join(re.findall(r"[a-z]+", text))


def digest(text):
    return hashlib.blake2b(text.encode(), digest_size=16).digest()


def order(complaint_id, salt=""):
    """Seeded order that does not depend on file or row order."""
    return hashlib.sha256(f"{SEED}{salt}:{complaint_id}".encode()).digest()


def read_rows(raw):
    files = sorted(glob.glob(f"{raw}/*.zip"))
    if not files:
        raise SystemExit(f"no zip files in {raw}")
    csv.field_size_limit(10**9)
    for path in files:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                with z.open(name) as f:
                    yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))


def in_window(row):
    return WINDOW[0] <= row["Date received"][:10] <= WINDOW[1]


def sample_texts(first, n):
    """Seeded sample of unique texts, ordered by the text so that copy counts do not matter."""
    keys = sorted(first, key=lambda h: order(h.hex(), "text"))[:n]
    return [first[h] for h in keys]


def near_duplicate_pairs(texts, threshold=NEAR_DUP, chunk=1000):
    """Pairs (i, j), i < j, whose word 5-gram sets have Jaccard similarity >= threshold."""
    vec = CountVectorizer(ngram_range=(5, 5), token_pattern=r"\S+", binary=True, dtype=np.int32)
    m = vec.fit_transform(normalize(clip(t)) for t in texts).tocsr()
    sizes = np.asarray(m.sum(axis=1)).ravel()
    mt = m.T.tocsr()
    for start in range(0, m.shape[0], chunk):
        inter = (m[start : start + chunk] @ mt).tocoo()
        i = inter.row + start
        j = inter.col
        keep = j > i
        i, j, both = i[keep], j[keep], inter.data[keep]
        hit = both / (sizes[i] + sizes[j] - both) >= threshold
        yield from zip(i[hit].tolist(), j[hit].tolist(), strict=True)


def drop_near_duplicates(texts):
    """Indices to keep: the first member of every cluster of near-duplicates."""
    parent = list(range(len(texts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in near_duplicate_pairs(texts):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)
    return [i for i in range(len(texts)) if find(i) == i]


def choose_issues(counts, coverage=ISSUE_COVERAGE):
    """Most frequent issues until they cover the share of rows. The rest become Other."""
    total = sum(counts.values())
    chosen, covered = [], 0
    for issue, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if covered / total >= coverage:
            break
        chosen.append(issue)
        covered += n
    return chosen


def percentiles(values):
    return {str(q): float(np.percentile(values, q)) for q in (5, 25, 50, 75, 90, 95, 99)}


def build(raw, stats_path):
    stats = {"window": WINDOW, "rows": 0, "rows_in_window": 0, "with_narrative": 0}
    products, issues, months = Counter(), Counter(), Counter()
    chars, words = [], []
    first = {}  # normalized hash -> (order key, id, labels)
    copies, conflicting = Counter(), set()
    for row in read_rows(raw):
        stats["rows"] += 1
        if not in_window(row):
            continue
        stats["rows_in_window"] += 1
        text = row["Consumer complaint narrative"].strip()
        if not text:
            continue
        stats["with_narrative"] += 1
        cid = int(row["Complaint ID"])
        labels = (row["Product"], merge_issue(row["Issue"]))
        products[row["Product"]] += 1
        issues[labels[1]] += 1
        months[row["Date received"][:7]] += 1
        chars.append(len(text))
        words.append(len(text.split()))
        h = digest(normalize(text))
        copies[h] += 1
        key = (order(cid), cid, labels)
        if h in first:
            if first[h][2] != labels:
                conflicting.add(h)
            key = min(key, first[h])
        first[h] = key

    unknown = set(products) - set(PRODUCTS)
    if unknown:
        raise SystemExit(f"unmapped products: {sorted(unknown)}")
    stats["products"] = dict(products.most_common())
    stats["issues"] = dict(issues.most_common())
    stats["months"] = dict(sorted(months.items()))
    stats["narrative_chars"] = percentiles(chars)
    stats["narrative_words"] = percentiles(words)
    stats["share_longer_than_clip"] = float(np.mean(np.array(chars) > MAX_CHARS))
    stats["exact_duplicates"] = {
        "unique_texts": len(first),
        "rows_removed": stats["with_narrative"] - len(first),
        "texts_with_copies": sum(n > 1 for n in copies.values()),
        "largest_group": max(copies.values()),
        "texts_with_conflicting_labels": len(conflicting),
    }

    pool = sample_texts(first, POOL)
    wanted = {cid: labels for _, cid, labels in pool}
    texts = {}
    for row in read_rows(raw):
        cid = int(row["Complaint ID"])
        if cid in wanted and in_window(row):
            texts[cid] = row["Consumer complaint narrative"].strip()
    ids = [cid for _, cid, _ in pool]
    kept = [ids[i] for i in drop_near_duplicates([texts[c] for c in ids])]
    stats["near_duplicates"] = {"pool": len(ids), "removed": len(ids) - len(kept), "threshold": NEAR_DUP}

    # a cluster's survivor sits wherever its earliest member did, so shuffle again before slicing
    kept.sort(key=lambda c: order(c, "split"))

    need = sum(SIZES.values())
    if len(kept) < need:
        raise SystemExit(f"only {len(kept)} texts after de-duplication, {need} needed")
    splits, start = {}, 0
    for name, size in SIZES.items():
        splits[name] = kept[start : start + size]
        start += size
    splits["subset"] = sorted(splits["test"], key=lambda c: order(c, "subset"))[:SUBSET]

    chosen = choose_issues(Counter(wanted[c][1] for c in splits["train"]))
    labels = {"products": list(PRODUCTS.values()), "issues": chosen + ["Other"]}
    split_counts = {}
    for name, members in splits.items():
        split_counts[name] = {
            "n": len(members),
            "products": dict(Counter(PRODUCTS[wanted[c][0]] for c in members).most_common()),
            "issues": dict(
                Counter(wanted[c][1] if wanted[c][1] in chosen else "Other" for c in members).most_common()
            ),
        }
    stats["splits"] = split_counts

    PROMPTS.mkdir(exist_ok=True)
    (PROMPTS / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    head = {"seed": SEED, "window": list(WINDOW)}
    body = ",\n".join(f'"{k}": {json.dumps(v, separators=(",", ":"))}' for k, v in (head | splits).items())
    (ROOT / "splits.json").write_text("{\n" + body + "\n}\n")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: stats[k] for k in ("rows_in_window", "with_narrative", "near_duplicates")}))


def check_leakage(split_texts):
    """Raise if any normalized text, or near-duplicate pair, spans two splits."""
    names, texts = [], []
    for name, members in split_texts.items():
        names += [name] * len(members)
        texts += members
    seen = {}
    for name, text in zip(names, texts, strict=True):
        if seen.setdefault(digest(normalize(text)), name) != name:
            raise ValueError(f"same text in {seen[digest(normalize(text))]} and {name}")
    for i, j in near_duplicate_pairs(texts):
        if names[i] != names[j]:
            raise ValueError(f"near-duplicate texts in {names[i]} and {names[j]}")


def export(raw, out):
    splits = json.loads((ROOT / "splits.json").read_text())
    issues = set(json.loads((PROMPTS / "labels.json").read_text())["issues"])
    names = ("train", "val", "test")
    wanted = {cid for name in names for cid in splits[name]}
    found = {}
    for row in read_rows(raw):
        cid = int(row["Complaint ID"])
        if cid in wanted and in_window(row):
            found[cid] = {
                "id": cid,
                "text": row["Consumer complaint narrative"].strip(),
                "product": PRODUCTS[row["Product"]],
                "issue": merge_issue(row["Issue"]) if merge_issue(row["Issue"]) in issues else "Other",
            }
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"{len(missing)} complaints in splits.json are not in {raw}")
    check_leakage({n: [found[c]["text"] for c in splits[n]] for n in names})
    os.makedirs(out, exist_ok=True)
    for name in (*names, "subset"):
        with open(f"{out}/{name}.jsonl", "w") as f:
            for cid in splits[name]:
                f.write(json.dumps(found[cid], ensure_ascii=False) + "\n")
        print(name, len(splits[name]))
    print("leakage check passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build", "export"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", help="export: output folder, outside the repository")
    ap.add_argument("--stats", help="build: where to write the data statistics")
    args = ap.parse_args()
    if args.command == "build":
        build(args.raw, args.stats)
    else:
        export(args.raw, args.out)


if __name__ == "__main__":
    main()
