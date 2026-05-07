"""Repetitive inputs: exact duplicates and near-duplicates."""
from __future__ import annotations

from typing import Any

import numpy as np

from noise_injection.config import GenerationConfig

Sample = dict[str, Any]

_PARAPHRASE_OPS = [
    "synonym_swap",
    "reorder_clauses",
    "add_filler",
    "remove_filler",
    "passive_voice",
]

_FILLER_WORDS = [
    "basically", "essentially", "actually", "literally", "honestly",
    "you know", "I mean", "like", "sort of", "kind of",
]


def exact_duplicate(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Flag sample to be emitted as an exact duplicate."""
    sample["_exact_duplicate"] = True
    return sample


def near_duplicate(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Create a paraphrastic variant of the input (Jaccard >= 0.8)."""
    text: str = sample["input"]
    words = text.split()
    if len(words) < 4:
        sample["_near_duplicate"] = True
        return sample

    op = rng.choice(_PARAPHRASE_OPS)

    if op == "synonym_swap":
        synonyms = {
            "big": "large", "small": "tiny", "fast": "quick", "good": "great",
            "bad": "poor", "happy": "glad", "sad": "unhappy", "help": "assist",
            "start": "begin", "end": "finish", "show": "display", "use": "utilize",
            "make": "create", "find": "locate", "get": "obtain", "give": "provide",
        }
        for i, w in enumerate(words):
            if w.lower() in synonyms:
                words[i] = synonyms[w.lower()]
                break

    elif op == "reorder_clauses":
        mid = len(words) // 2
        boundary = None
        for i in range(max(2, mid - 3), min(len(words) - 2, mid + 3)):
            if words[i][-1:] in ",.;":
                boundary = i + 1
                break
        if boundary and boundary < len(words) - 1:
            words = words[boundary:] + words[:boundary]

    elif op == "add_filler":
        filler = rng.choice(_FILLER_WORDS)
        pos = rng.integers(1, max(2, len(words)))
        words.insert(pos, filler)

    elif op == "remove_filler":
        lower_words = [w.lower().strip(",.;:!?") for w in words]
        for filler in _FILLER_WORDS:
            filler_tokens = filler.split()
            for i in range(len(lower_words) - len(filler_tokens) + 1):
                if lower_words[i:i + len(filler_tokens)] == filler_tokens:
                    words = words[:i] + words[i + len(filler_tokens):]
                    break

    elif op == "passive_voice":
        if len(words) >= 3:
            words[0], words[-1] = words[-1], words[0]

    sample["input"] = " ".join(words)
    sample["_near_duplicate"] = True
    return sample


REPETITION_PERTURBATIONS: list[tuple[str, callable]] = [
    ("repetition.exact_duplicate_rate", exact_duplicate),
    ("repetition.near_duplicate_rate", near_duplicate),
]
