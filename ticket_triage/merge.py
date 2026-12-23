"""Merge the adapter into the base model, ready for GGUF conversion.

python -m ticket_triage.merge --config configs/train.json --adapter <dir> --out <dir>

Also writes served_prompt.json: the text before and after the narrative, so the API can build
the training prompt without loading a tokenizer.
"""

import argparse
import json
from pathlib import Path

from ticket_triage.prompts import build_prompt, system_prompt


def served_prompt(tokenizer):
    mark = "NARRATIVE_GOES_HERE"
    prefix, suffix = build_prompt(tokenizer, system_prompt("finetune"), mark).split(mark)
    return {"prefix": prefix, "suffix": suffix}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/train.json")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg["revision"], torch_dtype=torch.float16
    )
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    tokenizer.save_pretrained(args.out)
    (Path(args.out) / "served_prompt.json").write_text(json.dumps(served_prompt(tokenizer), indent=2))
    print("merged model written to", args.out)


if __name__ == "__main__":
    main()
