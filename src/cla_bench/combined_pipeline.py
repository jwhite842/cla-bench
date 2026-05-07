from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random
from typing import Any

try:
    from noise_injection.config import GenerationConfig
    from noise_injection.pipeline import NoisePipeline
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from noise_injection.config import GenerationConfig
    from noise_injection.pipeline import NoisePipeline
from cla_bench.datasets import read_jsonl, write_jsonl
from cla_bench.fireworks_client import FireworksInferenceClient
from cla_bench.infer import sanitize_model_id


def build_combined_dataset(
    processed_dir: Path,
    output_dir: Path,
    benchmarks: list[str],
    num_samples: int | None,
    num_perturbations: int,
    seed: int = 42,
) -> dict[str, Path]:
    rng = Random(seed)
    outputs: dict[str, Path] = {}

    for benchmark in benchmarks:
        rows = read_jsonl(processed_dir / benchmark / "eval.jsonl")
        if num_samples is not None and num_samples < len(rows):
            rows = rng.sample(rows, k=num_samples)

        cfg = GenerationConfig(seed=seed, num_perturbed=num_perturbations)
        pipeline = NoisePipeline(cfg)
        combined_rows: list[dict[str, Any]] = []

        for row in rows:
            combined_rows.append(
                {
                    "benchmark": benchmark,
                    "example_id": row["example_id"],
                    "source_example_id": row["example_id"],
                    "variant_type": "original",
                    "perturbation_index": None,
                    "perturbations_applied": [],
                    "input": row["input"],
                    "ground_truth": row["ground_truth"],
                }
            )

            sample = {"input": row["input"]}
            for perturbation_index in range(num_perturbations):
                perturbed = pipeline.perturb_one(sample)
                combined_rows.append(
                    {
                        "benchmark": benchmark,
                        "example_id": f"{row['example_id']}::perturbed::{perturbation_index}",
                        "source_example_id": row["example_id"],
                        "variant_type": "perturbed",
                        "perturbation_index": perturbation_index,
                        "perturbations_applied": perturbed.get("_noise_applied", []),
                        "input": perturbed["input"],
                        "ground_truth": None,
                    }
                )

        benchmark_dir = output_dir / benchmark
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        combined_path = benchmark_dir / "combined_inputs.jsonl"
        write_jsonl(combined_path, combined_rows)
        outputs[benchmark] = combined_path

    return outputs


def infer_combined_dataset(
    combined_dir: Path,
    traces_dir: Path,
    benchmarks: list[str],
    client: FireworksInferenceClient,
    max_tokens: int = 512,
    seed: int = 42,
) -> dict[str, Path]:
    rng = Random(seed)
    current_time = datetime.now(UTC)
    outputs: dict[str, Path] = {}

    for benchmark in benchmarks:
        rows = read_jsonl(combined_dir / benchmark / "combined_inputs.jsonl")
        benchmark_dir = traces_dir / benchmark
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        output_path = benchmark_dir / f"{sanitize_model_id(client.model_id)}.jsonl"

        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                response = client.generate(prompt=row["input"], max_tokens=max_tokens)
                current_time = _next_timestamp(current_time, rng)
                trace = {
                    "timestamp": current_time.isoformat().replace("+00:00", "Z"),
                    "benchmark": row["benchmark"],
                    "example_id": row["example_id"],
                    "source_example_id": row["source_example_id"],
                    "variant_type": row["variant_type"],
                    "perturbation_index": row["perturbation_index"],
                    "perturbations_applied": row["perturbations_applied"],
                    "input": row["input"],
                    "ground_truth": row["ground_truth"],
                    "response": response,
                    "model_id": client.model_id,
                }
                handle.write(json.dumps(trace, ensure_ascii=True) + "\n")

        outputs[benchmark] = output_path

    return outputs


def _next_timestamp(previous: datetime, rng: Random) -> datetime:
    gap_ms = rng.randint(150, 1200)
    return previous + timedelta(milliseconds=gap_ms)
