"""Train a LoRA adapter that turns a complaint into the target JSON.

python -m ticket_triage.train_lora --config configs/train.json --data ../ticket-data/prepared \
    --out ../ticket-data/outputs/adapter

Loss is computed on the answer tokens only. The prompt tokens are exactly the ones the model
sees at inference time.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from ticket_triage.prompts import build_prompt, system_prompt, target
from ticket_triage.results import provenance, read_jsonl


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(tokenizer, system, row):
    """Prompt and answer are tokenized separately, as the prompt is on its own at inference."""
    prompt = build_prompt(tokenizer, system, row["text"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer = target(row["product"], row["issue"]) + tokenizer.eos_token
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch, pad_id):
    width = max(len(x["input_ids"]) for x in batch)

    def pad(key, value):
        return torch.tensor([x[key] + [value] * (width - len(x[key])) for x in batch])

    mask = torch.tensor([[1] * len(x["input_ids"]) + [0] * (width - len(x["input_ids"])) for x in batch])
    return {"input_ids": pad("input_ids", pad_id), "labels": pad("labels", -100), "attention_mask": mask}


def batches(examples, size, seed):
    """Shuffled batches of similar length, to waste less time on padding."""
    rng = random.Random(seed)
    index = list(range(len(examples)))
    rng.shuffle(index)
    out = []
    for i in range(0, len(index), size * 50):
        block = sorted(index[i : i + size * 50], key=lambda j: len(examples[j]["input_ids"]))
        out += [block[k : k + size] for k in range(0, len(block), size)]
    rng.shuffle(out)
    return [[examples[j] for j in b] for b in out]


def add_lora(model, cfg):
    lora = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def answer_loss(model, batch):
    """The model's own loss, with logits built only where an answer token is predicted.

    Logits for every position of a long batch do not fit in 16 GB.
    """
    next_labels = batch["labels"][:, 1:]
    keep = (next_labels != -100).any(0).nonzero().squeeze(1)
    logits = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], logits_to_keep=keep
    ).logits
    return torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), next_labels[:, keep].flatten())


@torch.inference_mode()
def validation_loss(model, examples, size, pad_id, device, amp):
    model.eval()
    total, tokens = 0.0, 0
    for i in range(0, len(examples), size):
        batch = {k: v.to(device) for k, v in collate(examples[i : i + size], pad_id).items()}
        n = int((batch["labels"][:, 1:] != -100).sum())
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            total += answer_loss(model, batch).item() * n
        tokens += n
    model.train()
    return total / tokens


def train(model, train_examples, val_examples, cfg, pad_id, log):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # the adapter trains in full precision
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    accum = cfg["grad_accum"]
    per_epoch = math.ceil(math.ceil(len(train_examples) / cfg["batch_size"]) / accum)
    total = per_epoch * cfg["epochs"]
    warmup = max(1, int(total * cfg["warmup_share"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / max(1, total - warmup)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    step, start, running = 0, time.time(), []
    for epoch in range(cfg["epochs"]):
        epoch_batches = batches(train_examples, cfg["batch_size"], cfg["seed"] + epoch)
        for i in range(0, len(epoch_batches), accum):
            group = [collate(b, pad_id) for b in epoch_batches[i : i + accum]]
            # weight every answer token in the group equally
            tokens = sum(int((b["labels"][:, 1:] != -100).sum()) for b in group)
            loss_sum = 0.0
            for batch in group:
                n = int((batch["labels"][:, 1:] != -100).sum())
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device, dtype=torch.float16, enabled=amp):
                    loss = answer_loss(model, batch) * n / tokens
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is not finite at step {step}")
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running.append(loss_sum)
            if step % cfg["log_every"] == 0 or step == total:
                log(
                    {
                        "step": step,
                        "of": total,
                        "epoch": epoch,
                        "loss": float(np.mean(running)),
                        "lr": scheduler.get_last_lr()[0],
                        "seconds": round(time.time() - start),
                    }
                )
                running = []
            if val_examples and (step % cfg["val_every"] == 0 or step == total):
                val = validation_loss(model, val_examples, cfg["batch_size"], pad_id, device, amp)
                log({"step": step, "val_loss": val, "seconds": round(time.time() - start)})
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/train.json")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="use only this many training rows, for trial runs")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    set_seed(cfg["seed"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    system = system_prompt("finetune")
    train_examples = [encode(tokenizer, system, r) for r in read_jsonl(f"{args.data}/train.jsonl")]
    train_examples = train_examples[: args.limit]
    val_examples = [encode(tokenizer, system, r) for r in read_jsonl(f"{args.data}/val.jsonl")]
    if args.limit:
        val_examples = val_examples[: args.limit]

    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        revision=cfg["revision"],
        torch_dtype=torch.float16 if cuda else torch.float32,
    )
    model.config.use_cache = False
    model = add_lora(model, cfg)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "train_log.jsonl").open("w")

    def log(entry):
        print(entry, flush=True)
        log_file.write(json.dumps(entry) + "\n")
        log_file.flush()

    start = time.time()
    train(model, train_examples, val_examples, cfg, tokenizer.pad_token_id, log)
    model.save_pretrained(out)
    info = {
        "config": cfg,
        "train_rows": len(train_examples),
        "val_rows": len(val_examples),
        "seconds": round(time.time() - start),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "torch": torch.__version__,
        "provenance": provenance(),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    log_file.close()


if __name__ == "__main__":
    main()
