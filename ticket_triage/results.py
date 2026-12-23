"""Reading data and writing result files."""

import hashlib
import json
import subprocess
from pathlib import Path

from ticket_triage.metrics import score
from ticket_triage.prompts import PROMPTS, ROOT, load_labels

PREREGISTERED = ["EVAL_PLAN.md", "prompts", "splits.json"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def git(*args):
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    files = sorted(PROMPTS.glob("*")) + [ROOT / "splits.json", ROOT / "EVAL_PLAN.md"]
    return {
        "eval_plan_commit": git("log", "-1", "--format=%H", "--", *PREREGISTERED),
        "eval_plan_modified": bool(git("status", "--porcelain", "--", *PREREGISTERED)),
        "code_commit": git("rev-parse", "HEAD"),
        "sha256": {str(f.relative_to(ROOT)): sha256(f) for f in files if f.exists()},
    }


def save(out, rows, extra, subset_ids=None, labels=None):
    """Write predictions.jsonl (identifiers and labels only) and metrics.json."""
    labels = labels or load_labels()
    out = Path(out)
    keep = ("id", "product", "issue", "pred")
    write_jsonl(out / "predictions.jsonl", [{k: r[k] for k in keep} for r in rows])
    metrics = dict(extra)
    metrics["provenance"] = provenance()
    # a run over just the served-model subset is not a test set score
    if not subset_ids or {r["id"] for r in rows} != set(subset_ids):
        metrics["test"] = score(rows, labels["products"], labels["issues"])
    if subset_ids:
        part = [r for r in rows if r["id"] in subset_ids]
        # only report the subset when every one of its examples was run
        if len(part) == len(subset_ids):
            metrics["subset"] = score(part, labels["products"], labels["issues"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def subset_ids():
    path = ROOT / "splits.json"
    return set(json.loads(path.read_text())["subset"]) if path.exists() else set()
