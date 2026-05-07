from __future__ import annotations

from pathlib import Path

from cla_bench.datasets import benchmark_names, prepare_benchmark


def prepare_all(output_dir: Path, benchmarks: list[str] | None = None, seed: int = 42) -> dict[str, dict[str, Path]]:
    selected = benchmarks or benchmark_names()
    results: dict[str, dict[str, Path]] = {}
    for benchmark in selected:
        results[benchmark] = prepare_benchmark(benchmark=benchmark, output_dir=output_dir, seed=seed)
    return results
