import json

import pytest

from tests import tiny
from ticket_triage import evaluate_llm
from ticket_triage.prompts import load_labels, parse, system_prompt, target
from ticket_triage.results import read_jsonl, save

LABELS = load_labels()
GOOD = target(LABELS["products"][0], LABELS["issues"][0])


def test_parse_accepts_only_the_exact_object():
    assert parse(GOOD, LABELS) == json.loads(GOOD)
    assert parse(f"  {GOOD}\n", LABELS) == json.loads(GOOD)


@pytest.mark.parametrize(
    "output",
    [
        "",
        "not json",
        f"```json\n{GOOD}\n```",
        f"{GOOD} Hope this helps.",
        f"Sure: {GOOD}",
        GOOD + GOOD,
        GOOD[:-1],
        '["a"]',
        json.dumps({"product": LABELS["products"][0]}),
        json.dumps(json.loads(GOOD) | {"note": "x"}),
        json.dumps(json.loads(GOOD) | {"product": "Spaceships"}),
        json.dumps(json.loads(GOOD) | {"issue": ["x"]}),
        GOOD[:-1] + f', "issue": {json.dumps(LABELS["issues"][0])}}}',
    ],
)
def test_parse_rejects_everything_else(output):
    assert parse(output, LABELS) is None


class Fake:
    def __init__(self, outputs):
        self.outputs = outputs

    def generate(self, prompts):
        assert len(prompts) == len(self.outputs)
        return [(o, 0.5) for o in self.outputs]


def test_run_scores_and_saves_no_text(tmp_path):
    data = tiny.rows(LABELS, 4)
    outputs = [target(r["product"], r["issue"]) for r in data[:3]] + ["no idea"]
    scored, raw, seconds = evaluate_llm.run(data, Fake(outputs), tiny.tokenizer(), "E", LABELS)
    metrics = save(tmp_path, scored, {"system": "E"}, {1, 4})
    assert metrics["test"]["both_exact"]["count"] == 3
    assert metrics["test"]["valid_json"]["count"] == 3
    assert metrics["subset"]["both_exact"] == metrics["subset"]["both_exact"] | {"count": 1, "n": 2}
    assert len(seconds) == 4 and raw[3]["output"] == "no idea"
    saved = read_jsonl(tmp_path / "predictions.jsonl")
    assert set(saved[0]) == {"id", "product", "issue", "pred"}


@pytest.mark.parametrize("kind", ["zero_shot", "few_shot"])
def test_prompts_list_every_label(kind):
    text = system_prompt(kind)
    for label in LABELS["products"] + LABELS["issues"]:
        assert label in text


def test_few_shot_answers_are_valid():
    answers = [x for x in system_prompt("few_shot").splitlines() if x.startswith("{")]
    assert len(answers) >= 5
    assert all(parse(a, LABELS) for a in answers)


class Dies:
    """Wraps a backend and stops it after a number of answers, as a lost session would."""

    def __init__(self, backend, after):
        self.backend, self.after, self.seen = backend, after, None

    def generate(self, prompts):
        self.seen = len(prompts)
        for i, answer in enumerate(self.backend.generate(prompts)):
            if i == self.after:
                raise KeyboardInterrupt
            yield answer


def test_interrupted_run_resumes_to_the_same_outputs(tmp_path):
    tok = tiny.tokenizer()
    tok.pad_token = tok.pad_token or tok.eos_token
    backend = evaluate_llm.HFBackend(tiny.model().eval(), tok, batch_size=4)
    data = tiny.rows(LABELS, 10)
    args = (tok, "D", LABELS)
    whole = evaluate_llm.run(data, backend, *args)[1]
    partial, settings = tmp_path / "raw.partial", {"system": "D"}
    with pytest.raises(KeyboardInterrupt):
        evaluate_llm.run(data, Dies(backend, 6), *args, partial, settings, 4)
    assert len(read_jsonl(partial)) == 1 + 6
    with partial.open("a") as f:
        f.write('{"id": 7, "out')  # killed in the middle of a write
    rest = Dies(backend, 99)
    assert evaluate_llm.run(data, rest, *args, partial, settings, 4)[1] == whole
    assert rest.seen == 6  # restarted on the batch boundary at 4
    with pytest.raises(SystemExit):
        evaluate_llm.run(data, backend, *args, partial, {"system": "A"}, 4)
