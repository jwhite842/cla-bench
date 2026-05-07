from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field


@dataclass
class TemporalConfig:
    """Controls temporal realism of generated logs."""
    latency_jitter_mu: float = 5.5
    latency_jitter_sigma: float = 0.8
    batch_effect_period: int = 50
    batch_effect_latency_multiplier: float = 3.0
    timeout_retry_rate: float = 0.015
    min_gap_seconds: float = 0.1
    max_gap_seconds: float = 5.0


@dataclass
class LinguisticNoiseConfig:
    typo_rate: float = 0.10
    misspelling_rate: float = 0.07
    syntactic_error_rate: float = 0.06
    grammatical_error_rate: float = 0.05
    casing_error_rate: float = 0.04
    punctuation_abuse_rate: float = 0.05
    abbreviation_rate: float = 0.03
    code_switching_rate: float = 0.02


@dataclass
class StructuralNoiseConfig:
    truncation_rate: float = 0.03
    preamble_injection_rate: float = 0.07
    instruction_following_rate: float = 0.04
    intra_duplication_rate: float = 0.015
    missing_modality_rate: float = 0.02
    very_long_input_rate: float = 0.015
    empty_input_rate: float = 0.007
    utf8_anomaly_rate: float = 0.007
    ocr_artifact_rate: float = 0.015
    html_remnant_rate: float = 0.02
    metadata_leakage_rate: float = 0.007


@dataclass
class AdversarialConfig:
    label_flip_rate: float = 0.03
    decision_boundary_rate: float = 0.03
    prompt_injection_rate: float = 0.02
    false_premise_rate: float = 0.03
    cross_benchmark_rate: float = 0.015
    jailbreak_rate: float = 0.01


@dataclass
class OffTaskConfig:
    off_domain_rate: float = 0.03
    meta_question_rate: float = 0.02
    gibberish_rate: float = 0.007
    retry_storm_rate: float = 0.007
    context_assumption_rate: float = 0.015
    verbatim_recall_rate: float = 0.01


@dataclass
class RepetitionConfig:
    exact_duplicate_rate: float = 0.03
    near_duplicate_rate: float = 0.05
    near_duplicate_jaccard_threshold: float = 0.8


@dataclass
class GenerationConfig:
    """Master config controlling all noise injection behaviour."""
    seed: int | None = None
    num_perturbed: int = 1

    clean_n: int = 100
    inference_n: int | None = None
    inference_fraction: float | None = None

    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    linguistic: LinguisticNoiseConfig = field(default_factory=LinguisticNoiseConfig)
    structural: StructuralNoiseConfig = field(default_factory=StructuralNoiseConfig)
    adversarial: AdversarialConfig = field(default_factory=AdversarialConfig)
    off_task: OffTaskConfig = field(default_factory=OffTaskConfig)
    repetition: RepetitionConfig = field(default_factory=RepetitionConfig)

    def resolve_inference_count(self, total: int) -> int:
        """Return how many train samples to convert to inference logs.

        ``inference_n`` (absolute count) takes precedence over
        ``inference_fraction``.  If neither is set, defaults to
        ``total - clean_n``.
        """
        if self.inference_n is not None:
            return min(self.inference_n, total)
        if self.inference_fraction is not None:
            return min(int(total * self.inference_fraction), total)
        return max(0, total - self.clean_n)

    def disable_all(self) -> GenerationConfig:
        """Return a copy with all noise rates set to zero."""
        cfg = dataclasses.replace(self)
        for sub_name in ("linguistic", "structural", "adversarial", "off_task", "repetition"):
            sub = getattr(cfg, sub_name)
            for f in dataclasses.fields(sub):
                if f.name.endswith("_rate"):
                    setattr(sub, f.name, 0.0)
        cfg.temporal = dataclasses.replace(cfg.temporal, timeout_retry_rate=0.0)
        return cfg
