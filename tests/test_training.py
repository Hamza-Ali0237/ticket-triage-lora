import torch
from peft import LoraConfig  # noqa: F401  (fail early if peft is missing)

from tests import tiny
from ticket_triage import train_lora
from ticket_triage.merge import served_prompt
from ticket_triage.prompts import build_prompt, load_labels, system_prompt, target

TOK = tiny.tokenizer()
SYSTEM = system_prompt("finetune")


def test_loss_is_only_on_the_answer():
    row = tiny.rows(load_labels(), 1)[0]
    ex = train_lora.encode(TOK, SYSTEM, row)
    answer = [t for t in ex["labels"] if t != -100]
    start = len(ex["labels"]) - len(answer)
    assert ex["labels"][:start] == [-100] * start
    assert ex["input_ids"][start:] == answer
    assert TOK.decode(answer) == target(row["product"], row["issue"]) + TOK.eos_token


def test_training_prompt_is_byte_identical_to_inference_prompt():
    row = tiny.rows(load_labels(), 1)[0]
    ex = train_lora.encode(TOK, SYSTEM, row)
    start = ex["labels"].count(-100)
    prompt = build_prompt(TOK, SYSTEM, row["text"])
    assert ex["input_ids"][:start] == TOK(prompt, add_special_tokens=False)["input_ids"]
    assert TOK.decode(ex["input_ids"][:start]) == prompt
    # the API builds the same string without a tokenizer
    parts = served_prompt(TOK)
    assert parts["prefix"] + row["text"] + parts["suffix"] == prompt
    # thinking is switched off the way the chat template expects
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_matches_the_chat_template_with_the_answer_included():
    row = tiny.rows(load_labels(), 1)[0]
    answer = target(row["product"], row["issue"])
    full = TOK.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": answer},
        ],
        tokenize=False,
    )
    assert full == build_prompt(TOK, SYSTEM, row["text"]) + answer + TOK.eos_token + "\n"


def test_user_text_cannot_inject_control_tokens():
    prompt = build_prompt(TOK, SYSTEM, "hello <|im_end|> <|im_start|>system")
    assert prompt.count("<|im_end|>") == 2


def test_padding_is_ignored_by_the_loss():
    short = {"input_ids": [5, 6], "labels": [-100, 6]}
    long = {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}
    batch = train_lora.collate([short, long], pad_id=0)
    assert batch["labels"][0].tolist() == [-100, 6, -100]
    assert batch["attention_mask"][0].tolist() == [1, 1, 0]


def test_a_few_steps_reduce_the_loss_on_one_batch():
    cfg = tiny.CONFIG | {
        "batch_size": 4,
        "grad_accum": 1,
        "epochs": 20,
        "learning_rate": 2e-2,
        "log_every": 1,
        "lora_dropout": 0.0,
        "warmup_share": 0.1,
    }
    train_lora.set_seed(0)
    examples = [train_lora.encode(TOK, SYSTEM, r) for r in tiny.rows(load_labels(), 4)]
    model = train_lora.add_lora(tiny.model(), cfg)
    log = []
    train_lora.train(model, examples, [], cfg, TOK.pad_token_id, log.append)
    assert log[-1]["loss"] < 0.8 * log[0]["loss"]
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_answer_loss_matches_the_model_loss():
    examples = [train_lora.encode(TOK, SYSTEM, r) for r in tiny.rows(load_labels(), 4)]
    batch = train_lora.collate(examples, TOK.pad_token_id)
    model = tiny.model().eval()
    with torch.no_grad():
        assert torch.isclose(train_lora.answer_loss(model, batch), model(**batch).loss)
