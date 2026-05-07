from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from cla_bench.datasets import write_jsonl
from cla_bench.combined_pipeline import build_combined_dataset, infer_combined_dataset
from cla_bench.infer import generate_traces, next_timestamp


class StubClient:
    def __init__(self, model_id: str = "accounts/fireworks/models/test-model") -> None:
        self.model_id = model_id

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        return f"answer:{prompt}:{max_tokens}"


def test_next_timestamp_is_monotonic() -> None:
    from random import Random

    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = next_timestamp(start, Random(1))
    assert end > start


def test_generate_traces_writes_required_fields(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    eval_dir = processed_dir / "gsm8k"
    eval_dir.mkdir(parents=True)
    write_jsonl(
        eval_dir / "eval.jsonl",
        [
            {
                "example_id": "a1",
                "input": "What is 1+1?",
                "ground_truth": "2",
            }
        ],
    )

    outputs = generate_traces(
        processed_dir=processed_dir,
        traces_dir=tmp_path / "traces",
        benchmarks=["gsm8k"],
        client=StubClient(),
        num_samples=None,
        max_tokens=64,
        seed=5,
    )

    content = outputs["gsm8k"].read_text(encoding="utf-8").strip()
    assert '"benchmark": "gsm8k"' in content
    assert '"example_id": "a1"' in content
    assert '"ground_truth": "2"' in content
    assert '"model_id": "accounts/fireworks/models/test-model"' in content


def test_generate_traces_samples_deterministically(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    eval_dir = processed_dir / "gsm8k"
    eval_dir.mkdir(parents=True)
    rows = [
        {"example_id": str(idx), "input": f"q{idx}", "ground_truth": f"a{idx}"}
        for idx in range(5)
    ]
    write_jsonl(eval_dir / "eval.jsonl", rows)

    traces_dir = tmp_path / "traces"
    outputs = generate_traces(
        processed_dir=processed_dir,
        traces_dir=traces_dir,
        benchmarks=["gsm8k"],
        client=StubClient(),
        num_samples=2,
        max_tokens=64,
        seed=11,
    )

    written = outputs["gsm8k"].read_text(encoding="utf-8").strip().splitlines()
    assert len(written) == 2


def test_build_combined_dataset_includes_original_and_perturbed_rows(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    eval_dir = processed_dir / "gsm8k"
    eval_dir.mkdir(parents=True)
    write_jsonl(
        eval_dir / "eval.jsonl",
        [
            {"example_id": "a1", "input": "What is 1+1?", "ground_truth": "2"},
            {"example_id": "a2", "input": "What is 2+2?", "ground_truth": "4"},
        ],
    )

    outputs = build_combined_dataset(
        processed_dir=processed_dir,
        output_dir=tmp_path / "combined",
        benchmarks=["gsm8k"],
        num_samples=1,
        num_perturbations=2,
        seed=7,
    )

    rows = outputs["gsm8k"].read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3
    assert '"variant_type": "original"' in rows[0]
    assert any('"variant_type": "perturbed"' in row for row in rows[1:])


def test_infer_combined_dataset_writes_variant_metadata(tmp_path: Path) -> None:
    combined_dir = tmp_path / "combined"
    benchmark_dir = combined_dir / "gsm8k"
    benchmark_dir.mkdir(parents=True)
    write_jsonl(
        benchmark_dir / "combined_inputs.jsonl",
        [
            {
                "benchmark": "gsm8k",
                "example_id": "a1",
                "source_example_id": "a1",
                "variant_type": "original",
                "perturbation_index": None,
                "perturbations_applied": [],
                "input": "What is 1+1?",
                "ground_truth": "2",
            },
            {
                "benchmark": "gsm8k",
                "example_id": "a1::perturbed::0",
                "source_example_id": "a1",
                "variant_type": "perturbed",
                "perturbation_index": 0,
                "perturbations_applied": ["inject_typo"],
                "input": "Wat is 1+1?",
                "ground_truth": None,
            },
        ],
    )

    outputs = infer_combined_dataset(
        combined_dir=combined_dir,
        traces_dir=tmp_path / "noisy_traces",
        benchmarks=["gsm8k"],
        client=StubClient(),
        max_tokens=64,
        seed=5,
    )

    content = outputs["gsm8k"].read_text(encoding="utf-8")
    assert '"variant_type": "original"' in content
    assert '"variant_type": "perturbed"' in content
    assert '"source_example_id": "a1"' in content
