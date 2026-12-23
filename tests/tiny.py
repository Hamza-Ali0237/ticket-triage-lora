"""A tiny random model with the real tokenizer and chat template, plus invented examples."""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from ticket_triage.prompts import ROOT

CONFIG = json.loads((ROOT / "configs" / "train.json").read_text())


def tokenizer():
    return AutoTokenizer.from_pretrained(CONFIG["model"], revision=CONFIG["revision"])


def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=151936,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        # large enough that an adapter alone can move the output, so the overfit test means something
        initializer_range=0.3,
    )
    return Qwen3ForCausalLM(cfg)


INVENTED = [
    ("A debt collector keeps calling me about a bill I already paid last spring.", 1),
    ("My bank charged an overdraft fee even though my deposit had cleared.", 2),
    ("There is an account on my credit report that I never opened.", 0),
    ("The card company will not remove a charge I disputed two months ago.", 3),
]


def rows(labels, n=8):
    """Invented complaints, labelled with whatever the fixed label sets hold."""
    out = []
    for i in range(n):
        text, product = INVENTED[i % len(INVENTED)]
        out.append(
            {
                "id": i + 1,
                "text": f"{text} Reference number {i}.",
                "product": labels["products"][product % len(labels["products"])],
                "issue": labels["issues"][i % len(labels["issues"])],
            }
        )
    return out


def write_workspace(folder, labels):
    """Model folder, data files and a short training config for a command line smoke run."""
    from ticket_triage.results import write_jsonl

    folder = Path(folder)
    model().save_pretrained(folder / "model")
    tokenizer().save_pretrained(folder / "model")
    for name, n in (("train", 32), ("val", 8), ("test", 8)):
        write_jsonl(folder / "data" / f"{name}.jsonl", rows(labels, n))
    cfg = CONFIG | {"model": str(folder / "model"), "revision": None, "val_every": 2, "log_every": 1}
    (folder / "train.json").write_text(json.dumps(cfg))
