"""Run every command line step once on CPU with a tiny random model and invented text.

The scores mean nothing. This only shows that the pieces fit together.

python -m tests.smoke
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from tests import tiny
from ticket_triage.prompts import load_labels


def sh(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        tiny.write_workspace(w, load_labels())
        data, cfg, model = str(w / "data"), str(w / "train.json"), str(w / "model")
        test = str(w / "data" / "test.jsonl")
        sh("ticket_triage.baseline", "--data", data, "--out", f"{w}/C")
        sh("ticket_triage.train_lora", "--config", cfg, "--data", data, "--out", f"{w}/adapter")
        for system in ("A", "B", "D"):
            extra = ["--adapter", f"{w}/adapter"] if system == "D" else []
            sh(
                "ticket_triage.evaluate_llm",
                "--system",
                system,
                "--model",
                model,
                "--data",
                test,
                "--out",
                f"{w}/{system}",
                "--raw",
                f"{w}/raw/{system}.jsonl",
                *extra,
            )
        sh("ticket_triage.compare", f"{w}/D", f"{w}/C", "--out", f"{w}/D_vs_C.json")
        sh("ticket_triage.merge", "--config", cfg, "--adapter", f"{w}/adapter", "--out", f"{w}/merged")
        print("smoke run passed")


if __name__ == "__main__":
    main()
