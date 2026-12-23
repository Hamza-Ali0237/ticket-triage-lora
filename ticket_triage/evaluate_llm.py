"""Run one language model system over a data file and score it.

python -m ticket_triage.evaluate_llm --system A --model <id> --data test.jsonl --out results/A
python -m ticket_triage.evaluate_llm --system D --model <id> --adapter outputs/adapter ...
python -m ticket_triage.evaluate_llm --system E --model <merged dir> --url http://127.0.0.1:8080 ...

A is zero-shot, B is few-shot, D is the fine-tuned model, E is the quantized model behind a
llama.cpp server. Decoding is greedy, there is one attempt per example and nothing is
repaired. Raw outputs may quote the narrative, so they go to --raw outside the repository.
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np

from ticket_triage.prompts import build_prompt, load_labels, parse, system_prompt
from ticket_triage.results import read_jsonl, save, subset_ids, write_jsonl

PROMPT_FOR = {"A": "zero_shot", "B": "few_shot", "D": "finetune", "E": "finetune"}
MAX_NEW_TOKENS = 96


class HFBackend:
    def __init__(self, model, tokenizer, batch_size):
        self.model, self.tok, self.batch_size = model, tokenizer, batch_size

    def generate(self, prompts):
        import torch

        self.tok.padding_side = "left"
        for i in range(0, len(prompts), self.batch_size):
            batch = self.tok(
                prompts[i : i + self.batch_size],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(self.model.device)
            with torch.inference_mode():
                out = self.model.generate(
                    **batch,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    pad_token_id=self.tok.pad_token_id,
                )
            new = out[:, batch["input_ids"].shape[1] :]
            for text in self.tok.batch_decode(new, skip_special_tokens=True):
                yield text, None
            print(f"{min(i + self.batch_size, len(prompts))}/{len(prompts)}", flush=True)


def completion(client, url, prompt):
    r = client.post(
        f"{url}/completion",
        json={
            "prompt": prompt,
            "n_predict": MAX_NEW_TOKENS,
            "temperature": 0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
        },
    )
    r.raise_for_status()
    return r.json()["content"]


class LlamaCppBackend:
    def __init__(self, url):
        self.url = url

    def generate(self, prompts):
        with httpx.Client(timeout=600) as client:
            for i, prompt in enumerate(prompts, 1):
                start = time.perf_counter()
                text = completion(client, self.url, prompt)
                yield text, time.perf_counter() - start
                if i % 25 == 0:
                    print(f"{i}/{len(prompts)}", flush=True)


def peak_memory_mb(pid):
    """Peak resident memory on Linux, current resident memory elsewhere."""
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024, "peak"
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(out.stdout) / 1024, "current"


def run(rows, backend, tokenizer, system, labels):
    prompt_text = system_prompt(PROMPT_FOR[system])
    prompts = [build_prompt(tokenizer, prompt_text, r["text"]) for r in rows]
    scored, raw, seconds = [], [], []
    for row, (text, took) in zip(rows, backend.generate(prompts), strict=True):
        scored.append({**row, "pred": parse(text, labels)})
        raw.append({"id": row["id"], "output": text})
        if took is not None:
            seconds.append(took)
    return scored, raw, seconds


def load_model(model_name, revision, adapter, dtype):
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kind = getattr(torch, dtype) if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=kind)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True, choices=sorted(PROMPT_FOR))
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--adapter", help="system D")
    ap.add_argument("--url", help="system E: llama.cpp server")
    ap.add_argument("--server-pid", type=int, help="system E: also record server memory")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", required=True, help="raw outputs, keep outside the repository")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if (args.system == "D") != bool(args.adapter):
        ap.error("--adapter is for system D, and system D needs it")
    if (args.system == "E") != bool(args.url):
        ap.error("--url is for system E, and system E needs it")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if args.url:
        backend = LlamaCppBackend(args.url)
    else:
        model = load_model(args.model, args.revision, args.adapter, args.dtype)
        backend = HFBackend(model, tokenizer, args.batch_size)

    rows = read_jsonl(args.data)[: args.limit]
    start = time.time()
    scored, raw, seconds = run(rows, backend, tokenizer, args.system, load_labels())
    extra = {
        "system": args.system,
        # a local folder is recorded by name only, not by where it sits
        "model": Path(args.model).name if Path(args.model).is_dir() else args.model,
        "revision": args.revision,
        "prompt": PROMPT_FOR[args.system],
        "seconds": round(time.time() - start, 1),
    }
    if seconds:
        extra["latency_seconds"] = {f"p{q}": float(np.percentile(seconds, q)) for q in (50, 95)}
        extra["latency_seconds"]["n"] = len(seconds)
        extra["cpu_count"] = os.cpu_count()
    if args.server_pid:
        mb, kind = peak_memory_mb(args.server_pid)
        extra["server_memory_mb"] = {"value": round(mb), "kind": kind}
    write_jsonl(args.raw, raw)
    metrics = save(args.out, scored, extra, subset_ids())
    print(metrics.get("test") or metrics["subset"])


if __name__ == "__main__":
    main()
