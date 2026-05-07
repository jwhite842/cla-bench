"""Benchmark ingestion: download, normalise, and split six benchmarks
into the common sample format used by the noise-injection pipeline.

Supported benchmarks:
    arc_challenge, gsm8k, triviaqa, humaneval, xsum, samsum

Each loader returns ``(train_samples, test_samples)`` where every sample
is a dict::

    {
        "timestamp": <ISO-8601 placeholder>,
        "input":     <the question / prompt text>,
        "response":  None,
        "model_id":  None,
        "_benchmark": <benchmark name>,
        "_ground_truth": <gold answer / solution>,
        "_split": "train" | "test",
    }

Benchmarks that ship with a train/test split use it directly.
HumanEval (test-only) is split 80/20.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from datasets import load_dataset, Dataset

Sample = dict[str, Any]

_PLACEHOLDER_TS = datetime(2025, 1, 1, tzinfo=timezone.utc).strftime(
    "%Y-%m-%dT%H:%M:%S.%f"
)[:-3] + "Z"


def _make_sample(
    input_text: str,
    ground_truth: str,
    benchmark: str,
    split: str,
) -> Sample:
    return {
        "timestamp": _PLACEHOLDER_TS,
        "input": input_text,
        "response": None,
        "model_id": None,
        "_benchmark": benchmark,
        "_ground_truth": ground_truth,
        "_split": split,
    }


def _split_80_20(
    dataset: Dataset,
    seed: int = 42,
) -> tuple[Dataset, Dataset]:
    """Deterministic 80/20 split for benchmarks without a train set."""
    split = dataset.train_test_split(test_size=0.2, seed=seed)
    return split["train"], split["test"]


# ── ARC-Challenge ──────────────────────────────────────────────────────

def _format_arc_choices(choices: dict) -> str:
    """Format ARC multiple-choice options as 'A) text  B) text ...'."""
    return "  ".join(
        f"{label}) {text}"
        for label, text in zip(choices["label"], choices["text"])
    )


def _load_arc_split(ds: Dataset, split_name: str) -> list[Sample]:
    samples: list[Sample] = []
    for row in ds:
        prompt = row["question"] + "\n" + _format_arc_choices(row["choices"])
        samples.append(_make_sample(
            input_text=prompt,
            ground_truth=row["answerKey"],
            benchmark="arc_challenge",
            split=split_name,
        ))
    return samples


def load_arc_challenge() -> tuple[list[Sample], list[Sample]]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    train = _load_arc_split(ds["train"], "train")
    test = _load_arc_split(ds["test"], "test")
    return train, test


# ── GSM8K ──────────────────────────────────────────────────────────────

def load_gsm8k() -> tuple[list[Sample], list[Sample]]:
    ds = load_dataset("openai/gsm8k", "main")
    out: dict[str, list[Sample]] = {"train": [], "test": []}
    for split_name in ("train", "test"):
        for row in ds[split_name]:
            out[split_name].append(_make_sample(
                input_text=row["question"],
                ground_truth=row["answer"],
                benchmark="gsm8k",
                split=split_name,
            ))
    return out["train"], out["test"]


# ── TriviaQA ───────────────────────────────────────────────────────────

def load_triviaqa() -> tuple[list[Sample], list[Sample]]:
    ds = load_dataset("trivia_qa", "rc.nocontext")
    out: dict[str, list[Sample]] = {"train": [], "test": []}
    for split_name, ds_split in [("train", "train"), ("test", "validation")]:
        for row in ds[ds_split]:
            answer = row["answer"]
            gold = answer["value"] if isinstance(answer, dict) else str(answer)
            out[split_name].append(_make_sample(
                input_text=row["question"],
                ground_truth=gold,
                benchmark="triviaqa",
                split=split_name,
            ))
    return out["train"], out["test"]


# ── HumanEval ──────────────────────────────────────────────────────────

def load_humaneval(seed: int = 42) -> tuple[list[Sample], list[Sample]]:
    ds = load_dataset("openai/openai_humaneval", split="test")
    train_ds, test_ds = _split_80_20(ds, seed=seed)

    def _convert(dataset: Dataset, split_name: str) -> list[Sample]:
        samples: list[Sample] = []
        for row in dataset:
            samples.append(_make_sample(
                input_text=row["prompt"],
                ground_truth=row["canonical_solution"],
                benchmark="humaneval",
                split=split_name,
            ))
        return samples

    return _convert(train_ds, "train"), _convert(test_ds, "test")


# ── XSum ───────────────────────────────────────────────────────────────

def load_xsum() -> tuple[list[Sample], list[Sample]]:
    ds = load_dataset("EdinburghNLP/xsum")
    out: dict[str, list[Sample]] = {"train": [], "test": []}
    for split_name in ("train", "test"):
        for row in ds[split_name]:
            out[split_name].append(_make_sample(
                input_text=row["document"],
                ground_truth=row["summary"],
                benchmark="xsum",
                split=split_name,
            ))
    return out["train"], out["test"]


# ── SAMSum ─────────────────────────────────────────────────────────────

def load_samsum() -> tuple[list[Sample], list[Sample]]:
    ds = load_dataset("knkarthick/samsum")
    out: dict[str, list[Sample]] = {"train": [], "test": []}
    for split_name in ("train", "test"):
        for row in ds[split_name]:
            out[split_name].append(_make_sample(
                input_text=row["dialogue"],
                ground_truth=row["summary"],
                benchmark="samsum",
                split=split_name,
            ))
    return out["train"], out["test"]


# ── Registry ───────────────────────────────────────────────────────────

_BENCHMARK_LOADERS: dict[str, callable] = {
    "arc_challenge": load_arc_challenge,
    "gsm8k": load_gsm8k,
    "triviaqa": load_triviaqa,
    "humaneval": load_humaneval,
    "xsum": load_xsum,
    "samsum": load_samsum,
}

_SEED_AWARE = {"humaneval"}


def load_benchmark(
    name: str,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample]]:
    """Load a benchmark by name.  Returns ``(train, test)``.

    *seed* is forwarded to loaders that perform their own split (e.g.
    HumanEval) so the partition is reproducible.
    """
    if name not in _BENCHMARK_LOADERS:
        raise ValueError(
            f"Unknown benchmark {name!r}. "
            f"Available: {sorted(_BENCHMARK_LOADERS)}"
        )
    loader = _BENCHMARK_LOADERS[name]
    if name in _SEED_AWARE:
        return loader(seed=seed)
    return loader()


def load_all_benchmarks(
    seed: int = 42,
) -> dict[str, tuple[list[Sample], list[Sample]]]:
    """Load every registered benchmark.  Returns ``{name: (train, test)}``."""
    return {name: load_benchmark(name, seed=seed) for name in _BENCHMARK_LOADERS}
