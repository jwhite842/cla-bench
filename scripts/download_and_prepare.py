from __future__ import annotations

import argparse
from pathlib import Path

from cla_bench.datasets import benchmark_names
from cla_bench.prepare import prepare_all


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare benchmarks.")
    parser.add_argument("--benchmarks", nargs="*", choices=benchmark_names(), default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_all(output_dir=args.output_dir, benchmarks=args.benchmarks, seed=args.seed)


if __name__ == "__main__":
    main()
