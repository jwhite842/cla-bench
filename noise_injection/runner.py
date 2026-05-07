"""Runner: end-to-end pipeline that trains a model on clean data, then
generates noisy inference logs and collects failures until a target count
is reached.

Usage::

    from noise_injection.runner import run_benchmark
    results = run_benchmark("gsm8k", target_failures=250, output_dir="runs/gsm8k")
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from noise_injection.config import GenerationConfig
from noise_injection.ingest import load_benchmark
from noise_injection.judge import LLMJudge
from noise_injection.pioneer import PioneerClient
from noise_injection.pipeline import NoisePipeline

logger = logging.getLogger(__name__)

Sample = dict[str, Any]


@dataclass
class InferenceLog:
    """Final output format for a single inference log entry."""
    timestamp: str
    input: str
    model_response: str
    judgement: dict[str, Any]
    source_sample: dict[str, Any]
    perturbations_applied: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "input": self.input,
            "model_response": self.model_response,
            "judgement": self.judgement,
            "source_sample": self.source_sample,
            "perturbations_applied": self.perturbations_applied,
        }


@dataclass
class RunResult:
    """Container for the full run output."""
    benchmark: str
    model_id: str
    clean_train: list[dict[str, Any]] = field(default_factory=list)
    failures: list[InferenceLog] = field(default_factory=list)
    passes: list[InferenceLog] = field(default_factory=list)
    total_evaluated: int = 0
    pool_exhausted: bool = False

    def save(self, output_dir: str | Path) -> Path:
        """Persist results to *output_dir* as JSONL files + a summary JSON."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        _write_jsonl(out / "clean_train.jsonl", self.clean_train)
        _write_jsonl(out / "inference_failures.jsonl", [f.to_dict() for f in self.failures])
        _write_jsonl(out / "inference_passes.jsonl", [p.to_dict() for p in self.passes])

        all_logs = [f.to_dict() for f in self.failures] + [p.to_dict() for p in self.passes]
        _write_jsonl(out / "inference_all.jsonl", all_logs)

        summary = {
            "benchmark": self.benchmark,
            "model_id": self.model_id,
            "clean_train_count": len(self.clean_train),
            "failure_count": len(self.failures),
            "pass_count": len(self.passes),
            "total_evaluated": self.total_evaluated,
            "pool_exhausted": self.pool_exhausted,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        logger.info("Results saved to %s", out)
        return out


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def _make_inference_log(sample: Sample) -> InferenceLog:
    source = {
        "input": sample.get("_source_input", sample.get("input", "")),
        "_ground_truth": sample.get("_ground_truth", ""),
        "_benchmark": sample.get("_benchmark", ""),
    }
    return InferenceLog(
        timestamp=sample.get("timestamp", datetime.now(timezone.utc).isoformat()),
        input=sample["input"],
        model_response=sample.get("model_response", ""),
        judgement=sample.get("judgement", {}),
        source_sample=source,
        perturbations_applied=sample.get("_noise_applied", []),
    )


def run_benchmark(
    benchmark_name: str,
    target_failures: int = 250,
    clean_n: int = 100,
    batch_size: int = 50,
    base_model: str = "Qwen/Qwen3-8B",
    epochs: int = 5,
    seed: int = 42,
    model_id: str | None = None,
    pioneer_api_key: str | None = None,
    openai_api_key: str | None = None,
    output_dir: str | Path | None = None,
    max_passes: int = 100,
) -> RunResult:
    """Run the full noise-injection pipeline for a single benchmark.

    1. Load benchmark and partition into clean (100) + inference pool.
    2. Fine-tune *base_model* on the clean set via Pioneer (skipped if
       *model_id* is provided).
    3. Iterate: perturb batches from the pool, run inference, judge,
       collect failures until *target_failures* is reached.
    4. If the pool is exhausted before reaching the target, reseed the
       pipeline RNG and loop through the pool again (up to *max_passes*
       total). Each pass produces different perturbations from the same
       source samples.
    5. If *output_dir* is set, persist results to disk automatically.

    Returns a :class:`RunResult` with all failures, passes, and clean
    training samples.
    """
    load_dotenv(override=True)

    logger.info("Loading benchmark: %s", benchmark_name)
    train, _ = load_benchmark(benchmark_name, seed=seed)
    logger.info("Loaded %d training samples", len(train))

    cfg = GenerationConfig(seed=seed, clean_n=clean_n)
    pipe = NoisePipeline(cfg)
    result = pipe.partition(train)

    clean_train = result.clean_train
    inference_pool = result.inference_logs
    logger.info("Partitioned: %d clean, %d inference pool", len(clean_train), len(inference_pool))

    # ── Step 1: Train ──────────────────────────────────────────────────

    pioneer = PioneerClient(api_key=pioneer_api_key)

    if model_id:
        logger.info("Reusing existing model: %s", model_id)
    else:
        logger.info("Training %s on %d clean samples...", base_model, len(clean_train))
        model_id = pioneer.train(
            clean_train,
            base_model=base_model,
            epochs=epochs,
        )
        logger.info("Training complete. model_id=%s", model_id)

    # ── Step 2: Failure collection loop (with pool recycling) ──────────

    judge = LLMJudge(api_key=openai_api_key)
    run_result = RunResult(benchmark=benchmark_name, model_id=model_id, clean_train=clean_train)

    for pass_num in range(1, max_passes + 1):
        if len(run_result.failures) >= target_failures:
            break

        if pass_num > 1:
            new_seed = seed + pass_num
            pipe.rng = np.random.default_rng(new_seed)
            logger.info(
                "Pool recycled — starting pass %d/%d (reseed=%d)",
                pass_num, max_passes, new_seed,
            )

        pool_idx = 0
        while len(run_result.failures) < target_failures and pool_idx < len(inference_pool):
            batch_end = min(pool_idx + batch_size, len(inference_pool))
            batch_sources = inference_pool[pool_idx:batch_end]
            pool_idx = batch_end

            perturbed_batch = [pipe.perturb_one(s) for s in batch_sources]

            logger.info(
                "Evaluating batch of %d (pass %d, pool %d/%d, failures so far: %d/%d)",
                len(perturbed_batch), pass_num, pool_idx, len(inference_pool),
                len(run_result.failures), target_failures,
            )

            evaluated = pioneer.infer(model_id, perturbed_batch)
            judged = judge.judge_batch(evaluated)

            for sample in judged:
                judgement = sample.get("judgement")
                if judgement is None:
                    logger.warning("Skipping sample with no judgement (judge exhausted retries)")
                    continue

                run_result.total_evaluated += 1
                log = _make_inference_log(sample)

                if judgement.get("passed", True):
                    run_result.passes.append(log)
                else:
                    run_result.failures.append(log)

                    if len(run_result.failures) >= target_failures:
                        break

            logger.info(
                "Batch done. Failures: %d/%d, Passes: %d, Total evaluated: %d",
                len(run_result.failures), target_failures,
                len(run_result.passes), run_result.total_evaluated,
            )

    if len(run_result.failures) < target_failures:
        run_result.pool_exhausted = True
        logger.warning(
            "Target not reached after %d passes (%d pool samples each). "
            "Collected %d/%d failures.",
            max_passes, len(inference_pool),
            len(run_result.failures), target_failures,
        )

    logger.info(
        "Run complete. %d failures, %d passes, %d total evaluated.",
        len(run_result.failures), len(run_result.passes), run_result.total_evaluated,
    )

    if output_dir is not None:
        run_result.save(output_dir)

    return run_result
