import pytest

from ticket_triage.compare import compare, verdict
from ticket_triage.metrics import bootstrap_diff, macro_f1, mcnemar_exact, score, wilson


def test_wilson_matches_known_values():
    low, high = wilson(58, 65)
    assert (round(low, 2), round(high, 2)) == (0.79, 0.95)
    assert wilson(0, 10)[0] == 0.0
    assert wilson(10, 10)[1] == 1.0


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)


def test_bootstrap_is_seeded_and_covers_the_difference():
    a, b = [1] * 60 + [0] * 40, [1] * 50 + [0] * 50
    low, high = bootstrap_diff(a, b)
    assert low < 0.10 < high
    assert [low, high] == bootstrap_diff(a, b)


def test_macro_f1_counts_missing_predictions_as_wrong():
    assert macro_f1(["a", "b"], ["a", None], ["a", "b", "c"]) == 0.5


def rows(preds):
    return [
        {"id": i, "product": "p", "issue": "q", "pred": {"product": "p", "issue": x} if x else None}
        for i, x in enumerate(preds)
    ]


def test_score_counts():
    s = score(rows(["q", "z", None]), ["p"], ["q", "z"])
    assert s["valid_json"]["count"] == 2
    assert s["product_exact"]["count"] == 2
    assert s["both_exact"]["count"] == 1


def test_compare_and_verdicts():
    result = compare(rows(["q"] * 20), rows([None] * 10 + ["q"] * 10))
    assert (result["only_a_correct"], result["only_b_correct"]) == (10, 0)
    assert result["verdict_for_a"] == "win"
    assert verdict(0.01, 0.005, 0.015) == "tie"  # real but too small
    assert verdict(0.03, -0.01, 0.07) == "tie"  # large but not clear
    assert verdict(-0.03, -0.05, -0.01) == "loss"


def test_compare_refuses_unpaired_runs():
    with pytest.raises(SystemExit):
        compare(rows(["q", "q"]), rows(["q"]))
