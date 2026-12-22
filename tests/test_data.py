import pytest

from ticket_triage.data import (
    check_leakage,
    choose_issues,
    digest,
    drop_near_duplicates,
    normalize,
    order,
    sample_texts,
)

LETTER = (
    "I am writing to dispute an item that appears on my report. This account does not belong to me "
    "and I request that you remove it within thirty days as the law requires. Dated XX/XX/2024."
)
OTHER = "My mortgage servicer lost the payment I mailed and then charged me a late fee for that month."


def test_normalize_ignores_redactions_and_numbers():
    assert normalize("Paid $120 on XX/XX/2024 to XXXX.") == "paid on to"


def test_near_duplicates_keep_the_first_of_each_cluster():
    variant = LETTER.replace("XX/XX/2024", "XX/XX/2025") + " Thanks."
    assert drop_near_duplicates([LETTER, OTHER, variant]) == [0, 1]


def test_leakage_check():
    check_leakage({"train": [LETTER], "test": [OTHER]})
    with pytest.raises(ValueError):
        check_leakage({"train": [LETTER], "test": [OTHER, LETTER.upper()]})
    with pytest.raises(ValueError):
        check_leakage({"train": [LETTER], "test": [LETTER + " Thanks."]})


def test_rare_issues_are_left_for_other():
    assert choose_issues({"a": 80, "b": 15, "c": 3, "d": 2}, coverage=0.95) == ["a", "b"]


def test_heavily_copied_texts_are_not_pulled_to_the_front():
    first = {}
    for n in range(2000):
        copies = 50 if n % 2 else 1
        cid = min(range(n * 100, n * 100 + copies), key=order)
        first[digest(f"text {n}")] = (order(cid), cid, copies)
    head = sample_texts(first, 500)
    assert 200 < sum(c == 50 for _, _, c in head) < 300
