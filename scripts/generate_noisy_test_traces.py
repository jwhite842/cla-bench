from __future__ import annotations

import argparse
from pathlib import Path

from cla_bench.combined_pipeline import build_combined_dataset, infer_combined_dataset
from cla_bench.datasets import benchmark_names
from cla_bench.fireworks_client import DEFAULT_FIREWORKS_BASE_URL, FireworksInferenceClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample test questions, generate perturbed variants, combine originals and perturbations, and run Fireworks inference."
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--benchmarks", nargs="*", choices=benchmark_names(), default=None)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--combined-dir", type=Path, default=Path("data/combined"))
    parser.add_argument("--traces-dir", type=Path, default=Path("data/noisy_traces"))
    parser.add_argument("--base-url", default=DEFAULT_FIREWORKS_BASE_URL)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--num-perturbations", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmarks = args.benchmarks or benchmark_names()
    build_combined_dataset(
        processed_dir=args.processed_dir,
        output_dir=args.combined_dir,
        benchmarks=benchmarks,
        num_samples=args.num_samples,
        num_perturbations=args.num_perturbations,
        seed=args.seed,
    )
    client = FireworksInferenceClient(model_id=args.model_id, base_url=args.base_url)
    infer_combined_dataset(
        combined_dir=args.combined_dir,
        traces_dir=args.traces_dir,
        benchmarks=benchmarks,
        client=client,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
