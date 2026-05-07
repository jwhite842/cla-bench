from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset


DEFAULT_SEED = 42


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    dataset_path: str
    dataset_name: str | None = None


BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "arc_challenge": BenchmarkSpec(
        name="arc_challenge",
        dataset_path="ai2_arc",
        dataset_name="ARC-Challenge",
    ),
    "gsm8k": BenchmarkSpec(
        name="gsm8k",
        dataset_path="gsm8k",
        dataset_name="main",
    ),
    "triviaqa": BenchmarkSpec(
        name="triviaqa",
        dataset_path="trivia_qa",
        dataset_name="rc",
    ),
    "humaneval": BenchmarkSpec(
        name="humaneval",
        dataset_path="openai_humaneval",
        dataset_name=None,
    ),
    "xsum": BenchmarkSpec(
        name="xsum",
        dataset_path="xsum",
        dataset_name=None,
    ),
    "samsum": BenchmarkSpec(
        name="samsum",
        dataset_path="knkarthick/samsum",
        dataset_name=None,
    ),
}


def benchmark_names() -> list[str]:
    return list(BENCHMARK_SPECS.keys())


def load_benchmark_dataset(benchmark: str) -> DatasetDict:
    spec = BENCHMARK_SPECS[benchmark]
    if spec.dataset_name is None:
        return load_dataset(spec.dataset_path)
    return load_dataset(spec.dataset_path, spec.dataset_name)


def prepare_benchmark(benchmark: str, output_dir: Path, seed: int = DEFAULT_SEED) -> dict[str, Path]:
    dataset = load_benchmark_dataset(benchmark)
    train_split, eval_source_split = resolve_train_eval_source_split(dataset, seed=seed)
    eval_split, test_split = split_eval_and_test(eval_source_split, seed=seed)
    benchmark_dir = output_dir / benchmark
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    train_path = benchmark_dir / "train.jsonl"
    eval_path = benchmark_dir / "eval.jsonl"
    test_path = benchmark_dir / "test.jsonl"

    write_jsonl(train_path, normalize_split(benchmark, train_split, split_name="train"))
    write_jsonl(eval_path, normalize_split(benchmark, eval_split, split_name="eval"))
    write_jsonl(test_path, normalize_split(benchmark, test_split, split_name="test"))
    return {"train": train_path, "eval": eval_path, "test": test_path}


def resolve_train_eval_source_split(dataset: DatasetDict, seed: int = DEFAULT_SEED) -> tuple[Dataset, Dataset]:
    if "train" in dataset and "validation" in dataset and "test" in dataset:
        validation_answer = dataset["validation"][0].get("answer")
        test_answer = dataset["test"][0].get("answer")
        if _has_labeled_answer(validation_answer) and not _has_labeled_answer(test_answer):
            return dataset["train"], dataset["validation"]
    if "train" in dataset and "test" in dataset:
        return dataset["train"], dataset["test"]
    if "train" in dataset and "validation" in dataset:
        return dataset["train"], dataset["validation"]
    if "validation" in dataset and "test" in dataset:
        return dataset["validation"], dataset["test"]

    source_name = next(iter(dataset.keys()))
    source_split = dataset[source_name]
    derived = source_split.train_test_split(test_size=0.2, seed=seed)
    return derived["train"], derived["test"]


def split_eval_and_test(split: Dataset, seed: int = DEFAULT_SEED) -> tuple[Dataset, Dataset]:
    derived = split.train_test_split(test_size=0.5, seed=seed)
    return derived["train"], derived["test"]


def normalize_split(benchmark: str, split: Dataset, split_name: str) -> list[dict[str, Any]]:
    normalizer = NORMALIZERS[benchmark]
    rows: list[dict[str, Any]] = []
    for index, example in enumerate(split):
        row = normalizer(example)
        if not _is_non_empty_text(row.get("input")):
            continue
        row["benchmark"] = benchmark
        row["example_id"] = str(example.get("id", index))
        row["split"] = split_name
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def _is_non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_labeled_answer(answer: Any) -> bool:
    if not isinstance(answer, dict):
        return False
    value = answer.get("value")
    return isinstance(value, str) and value.strip() not in {"", "<unk>"}


def _normalize_arc(example: dict[str, Any]) -> dict[str, Any]:
    labels = example["choices"]["label"]
    texts = example["choices"]["text"]
    choice_lines = [f"{label}. {text}" for label, text in zip(labels, texts, strict=True)]
    answer_key = example["answerKey"]
    answer_text = ""
    for label, text in zip(labels, texts, strict=True):
        if label == answer_key:
            answer_text = text
            break
    return {
        "input": f"Question: {example['question']}\nChoices:\n" + "\n".join(choice_lines),
        "ground_truth": answer_text or answer_key,
    }


def _normalize_gsm8k(example: dict[str, Any]) -> dict[str, Any]:
    answer = example["answer"]
    final_answer = answer.split("####")[-1].strip() if "####" in answer else answer.strip()
    return {
        "input": example["question"],
        "ground_truth": final_answer,
    }


def _normalize_triviaqa(example: dict[str, Any]) -> dict[str, Any]:
    answer = example["answer"]
    return {
        "input": example["question"],
        "ground_truth": answer["value"],
        "aliases": answer.get("aliases", []),
    }


def _normalize_humaneval(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "input": example["prompt"],
        "ground_truth": example["canonical_solution"],
        "entry_point": example.get("entry_point"),
        "test": example.get("test"),
    }


def _normalize_xsum(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "input": example["document"],
        "ground_truth": example["summary"],
    }


def _normalize_samsum(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "input": example["dialogue"],
        "ground_truth": example["summary"],
    }


NORMALIZERS = {
    "arc_challenge": _normalize_arc,
    "gsm8k": _normalize_gsm8k,
    "triviaqa": _normalize_triviaqa,
    "humaneval": _normalize_humaneval,
    "xsum": _normalize_xsum,
    "samsum": _normalize_samsum,
}
