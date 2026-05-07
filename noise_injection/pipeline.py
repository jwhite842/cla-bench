from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from noise_injection.config import GenerationConfig
from noise_injection.temporal import apply_temporal_realism
from noise_injection.linguistic import LINGUISTIC_PERTURBATIONS
from noise_injection.structural import STRUCTURAL_PERTURBATIONS
from noise_injection.adversarial import ADVERSARIAL_PERTURBATIONS
from noise_injection.off_task import OFF_TASK_PERTURBATIONS
from noise_injection.repetition import REPETITION_PERTURBATIONS

Sample = dict[str, Any]

ALL_PERTURBATION_GROUPS = [
    LINGUISTIC_PERTURBATIONS,
    STRUCTURAL_PERTURBATIONS,
    ADVERSARIAL_PERTURBATIONS,
    OFF_TASK_PERTURBATIONS,
    REPETITION_PERTURBATIONS,
]


@dataclass
class GenerationResult:
    """Container returned by :meth:`NoisePipeline.generate`.

    Attributes
    ----------
    inference_logs : list[Sample]
        Perturbed samples (noisy inference logs).  Each carries
        ``_source_idx`` (position in the original train list) and
        ``_source_input`` (the verbatim original input text) so you
        can trace every log back to its origin.
    clean_train : list[Sample]
        The portion of the training set that was **not** selected for
        inference-log generation — returned untouched.
    """
    inference_logs: list[Sample] = field(default_factory=list)
    clean_train: list[Sample] = field(default_factory=list)


class NoisePipeline:
    """Orchestrates noise injection on input samples."""

    def __init__(self, config: GenerationConfig | None = None):
        self.config = config or GenerationConfig()
        self.rng = np.random.default_rng(self.config.seed)

    # ── internal helpers ───────────────────────────────────────────────

    def _collect_applicable(self) -> list[tuple[float, callable]]:
        """Gather all (rate, perturbation_fn) pairs from registered groups."""
        pairs: list[tuple[float, callable]] = []
        for group in ALL_PERTURBATION_GROUPS:
            for rate_path, fn in group:
                rate = self._resolve_rate(rate_path)
                if rate > 0:
                    pairs.append((rate, fn))
        return pairs

    def _resolve_rate(self, dotted_path: str) -> float:
        """Resolve 'linguistic.typo_rate' -> self.config.linguistic.typo_rate."""
        obj: Any = self.config
        for part in dotted_path.split("."):
            obj = getattr(obj, part)
        return float(obj)

    # ── low-level perturbation ─────────────────────────────────────────

    def perturb(self, sample: Sample) -> list[Sample]:
        """Return a list of perturbed copies of *sample*.

        The number of copies is controlled by ``config.num_perturbed``.
        Each copy independently rolls against every noise rate to decide
        which perturbations to apply.  Temporal realism is always applied
        to the resulting set of samples.
        """
        applicable = self._collect_applicable()
        results: list[Sample] = []

        for _ in range(self.config.num_perturbed):
            s = copy.deepcopy(sample)
            applied_labels: list[str] = []

            for rate, fn in applicable:
                if self.rng.random() < rate:
                    s = fn(s, self.rng, self.config)
                    applied_labels.append(fn.__name__)

            s["_noise_applied"] = applied_labels
            results.append(s)

        results = apply_temporal_realism(results, self.rng, self.config.temporal)
        return results

    def perturb_batch(self, samples: list[Sample]) -> list[Sample]:
        """Perturb every sample in a batch and return the flattened result."""
        applicable = self._collect_applicable()
        out: list[Sample] = []

        for sample in samples:
            for _ in range(self.config.num_perturbed):
                s = copy.deepcopy(sample)
                applied_labels: list[str] = []

                for rate, fn in applicable:
                    if self.rng.random() < rate:
                        s = fn(s, self.rng, self.config)
                        applied_labels.append(fn.__name__)

                s["_noise_applied"] = applied_labels
                out.append(s)

        out = apply_temporal_realism(out, self.rng, self.config.temporal)
        return out

    # ── high-level generation ──────────────────────────────────────────

    def partition(self, train_samples: list[Sample]) -> GenerationResult:
        """Split *train_samples* into a clean training set and an inference pool.

        ``config.clean_n`` samples are selected for clean training (default 100).
        The remainder becomes the inference pool, stored in ``inference_logs``
        (unperturbed at this stage — use :meth:`perturb_one` to generate
        noisy versions on demand).
        """
        n_total = len(train_samples)
        n_clean = min(self.config.clean_n, n_total)

        indices = np.arange(n_total)
        self.rng.shuffle(indices)

        clean_indices = set(indices[:n_clean].tolist())

        clean: list[Sample] = []
        pool: list[Sample] = []

        for idx, sample in enumerate(train_samples):
            if idx in clean_indices:
                clean.append(copy.deepcopy(sample))
            else:
                s = copy.deepcopy(sample)
                s["_source_idx"] = idx
                pool.append(s)

        return GenerationResult(inference_logs=pool, clean_train=clean)

    def perturb_one(self, sample: Sample) -> Sample:
        """Apply noise to a single sample and return the perturbed copy.

        Unlike :meth:`perturb`, this returns exactly one sample (no temporal
        expansion) for use in the failure-collection loop.
        """
        applicable = self._collect_applicable()
        s = copy.deepcopy(sample)
        original_input = s["input"]
        applied_labels: list[str] = []

        for rate, fn in applicable:
            if self.rng.random() < rate:
                s = fn(s, self.rng, self.config)
                applied_labels.append(fn.__name__)

        s["_noise_applied"] = applied_labels
        s["_source_input"] = original_input
        return s

    def generate(self, train_samples: list[Sample]) -> GenerationResult:
        """Partition *train_samples* and perturb the inference pool.

        ``config.clean_n`` samples become clean training data.  The rest
        are perturbed into noisy inference logs.  Each log carries
        ``_source_idx`` and ``_source_input`` for provenance.
        """
        result = self.partition(train_samples)

        logs: list[Sample] = []
        applicable = self._collect_applicable()

        for source_sample in result.inference_logs:
            original_input = source_sample["input"]
            source_idx = source_sample.get("_source_idx")

            for _ in range(self.config.num_perturbed):
                s = copy.deepcopy(source_sample)
                applied_labels: list[str] = []

                for rate, fn in applicable:
                    if self.rng.random() < rate:
                        s = fn(s, self.rng, self.config)
                        applied_labels.append(fn.__name__)

                s["_noise_applied"] = applied_labels
                s["_source_idx"] = source_idx
                s["_source_input"] = original_input
                logs.append(s)

        logs = apply_temporal_realism(logs, self.rng, self.config.temporal)

        return GenerationResult(inference_logs=logs, clean_train=result.clean_train)
