from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random

from cla_bench.datasets import read_jsonl
from cla_bench.fireworks_client import FireworksInferenceClient


def sanitize_model_id(model_id: str) -> str:
    return model_id.replace("/", "__")


def generate_traces(
    processed_dir: Path,
    traces_dir: Path,
    benchmarks: list[str],
    client: FireworksInferenceClient,
    num_samples: int | None = None,
    max_tokens: int = 512,
    seed: int = 42,
) -> dict[str, Path]:
    rng = Random(seed)
    current_time = datetime.now(UTC)
    outputs: dict[str, Path] = {}

    for benchmark in benchmarks:
        rows = read_jsonl(processed_dir / benchmark / "eval.jsonl")
        if num_samples is not None and num_samples < len(rows):
            rows = rng.sample(rows, k=num_samples)

        benchmark_dir = traces_dir / benchmark
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        output_path = benchmark_dir / f"{sanitize_model_id(client.model_id)}.jsonl"

        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                response = client.generate(prompt=row["input"], max_tokens=max_tokens)
                current_time = next_timestamp(current_time, rng)
                trace = {
                    "timestamp": current_time.isoformat().replace("+00:00", "Z"),
                    "benchmark": benchmark,
                    "example_id": row["example_id"],
                    "input": row["input"],
                    "ground_truth": row["ground_truth"],
                    "response": response,
                    "model_id": client.model_id,
                }
                handle.write(json.dumps(trace, ensure_ascii=True) + "\n")

        outputs[benchmark] = output_path

    return outputs


def next_timestamp(previous: datetime, rng: Random) -> datetime:
    gap_ms = rng.randint(150, 1200)
    return previous + timedelta(milliseconds=gap_ms)
