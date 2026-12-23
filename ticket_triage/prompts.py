"""Prompt building and strict parsing, shared by training, evaluation and serving."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"

# the narrative is cut to this many characters for every system, the baseline included
MAX_CHARS = 2000


def load_labels():
    return json.loads((PROMPTS / "labels.json").read_text())


def clip(text):
    # "<|" starts the control tokens of chat templates, so user text must not carry it through
    return text.strip().replace("<|", "< |")[:MAX_CHARS]


def system_prompt(kind):
    """kind: zero_shot, few_shot or finetune."""
    return (PROMPTS / f"{kind}.txt").read_text().rstrip("\n")


def build_prompt(tokenizer, system, narrative):
    """The exact string the model sees before it starts answering."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": clip(narrative)}]
    # enable_thinking=False is read by Qwen3 templates and ignored by templates without it
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def target(product, issue):
    return json.dumps({"product": product, "issue": issue}, ensure_ascii=False)


def parse(output, labels):
    """Return {"product", "issue"} only if the whole output is exactly that JSON object.

    Surrounding whitespace is allowed. Code fences, extra text, extra or repeated keys and labels
    outside the fixed sets all count as invalid. Nothing is repaired.
    """

    def no_repeats(pairs):
        if len({k for k, _ in pairs}) != len(pairs):
            raise ValueError("repeated key")
        return dict(pairs)

    try:
        value = json.loads(output.strip(), object_pairs_hook=no_repeats)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"product", "issue"}:
        return None
    if value["product"] not in labels["products"] or value["issue"] not in labels["issues"]:
        return None
    return value
