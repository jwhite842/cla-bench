from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from noise_injection.judge import LLMJudge
from cla_bench.datasets import benchmark_names, read_jsonl
from cla_bench.infer import sanitize_model_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Populate LLM judgements for final noisy trace records.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--benchmarks", nargs="*", choices=benchmark_names(), default=None)
    parser.add_argument("--input-dir", type=Path, default=Path("data/noisy_traces"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/judged_traces"))
    parser.add_argument("--judge-model", default="gpt-4.1-mini")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    judge = LLMJudge(model=args.judge_model)
    benchmarks = args.benchmarks or benchmark_names()
    model_filename = f"{sanitize_model_id(args.model_id)}.jsonl"

    for benchmark in benchmarks:
        input_path = args.input_dir / benchmark / model_filename
        rows = read_jsonl(input_path)

        output_dir = args.output_dir / benchmark
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / model_filename

        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                judged = judge.judge(
                    {
                        "_benchmark": row["benchmark"],
                        "input": row["input"],
                        "model_response": row["response"],
                    }
                )
                row["judgement"] = judged["judgement"]
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
