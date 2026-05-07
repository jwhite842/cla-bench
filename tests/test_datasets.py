from __future__ import annotations

from datasets import Dataset, DatasetDict

from cla_bench.datasets import normalize_split, resolve_train_eval_source_split, split_eval_and_test


def test_resolve_train_eval_source_split_uses_native_test() -> None:
    dataset = DatasetDict(
        {
            "train": Dataset.from_list([{"value": 1}, {"value": 2}]),
            "test": Dataset.from_list([{"value": 3}]),
        }
    )

    train_split, test_split = resolve_train_eval_source_split(dataset, seed=123)
    assert len(train_split) == 2
    assert len(test_split) == 1


def test_resolve_train_eval_source_split_derives_deterministically() -> None:
    dataset = DatasetDict({"validation": Dataset.from_list([{"value": idx} for idx in range(10)])})
    first_train, first_test = resolve_train_eval_source_split(dataset, seed=7)
    second_train, second_test = resolve_train_eval_source_split(dataset, seed=7)

    assert first_train["value"] == second_train["value"]
    assert first_test["value"] == second_test["value"]


def test_resolve_train_eval_source_split_prefers_labeled_validation_over_unlabeled_test() -> None:
    dataset = DatasetDict(
        {
            "train": Dataset.from_list([{"question": "q1", "answer": {"value": "a1"}}]),
            "validation": Dataset.from_list([{"question": "q2", "answer": {"value": "a2"}}]),
            "test": Dataset.from_list([{"question": "q3", "answer": {"value": "<unk>"}}]),
        }
    )

    train_split, test_split = resolve_train_eval_source_split(dataset, seed=123)
    assert train_split["question"] == ["q1"]
    assert test_split["question"] == ["q2"]


def test_split_eval_and_test_halves_deterministically() -> None:
    split = Dataset.from_list([{"value": idx} for idx in range(10)])
    eval_split, test_split = split_eval_and_test(split, seed=9)
    eval_split_second, test_split_second = split_eval_and_test(split, seed=9)

    assert len(eval_split) == 5
    assert len(test_split) == 5
    assert eval_split["value"] == eval_split_second["value"]
    assert test_split["value"] == test_split_second["value"]


def test_normalize_split_sets_required_fields() -> None:
    split = Dataset.from_list(
        [
            {
                "question": "2+2?",
                "answer": "4 #### 4",
            }
        ]
    )

    rows = normalize_split("gsm8k", split, split_name="test")
    row = rows[0]
    assert row["benchmark"] == "gsm8k"
    assert row["split"] == "test"
    assert row["example_id"] == "0"
    assert row["input"] == "2+2?"
    assert row["ground_truth"] == "4"


def test_normalize_split_drops_empty_inputs() -> None:
    split = Dataset.from_list(
        [
            {"document": "real text", "summary": "s1"},
            {"document": "   ", "summary": "s2"},
        ]
    )

    rows = normalize_split("xsum", split, split_name="train")
    assert len(rows) == 1
    assert rows[0]["input"] == "real text"
