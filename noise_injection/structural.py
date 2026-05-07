"""Structural noise: truncation, preambles, duplication, encoding artefacts, etc."""
from __future__ import annotations

from typing import Any

import numpy as np

from noise_injection.config import GenerationConfig

Sample = dict[str, Any]

PREAMBLE_TEMPLATES = [
    "Hi, I was wondering if you could help me with this: ",
    "Hey there! Quick question — ",
    "Hello, I need some assistance. ",
    "So I have this question: ",
    "Can you help me out? Here goes: ",
    "Hi! I'm not sure if this is the right place but ",
    "Hey, sorry to bother you, but ",
    "I was hoping you could answer this for me: ",
    "Okay so basically ",
    "Um, so my question is ",
    "Hi there, I've been struggling with this — ",
    "Hello! I was told you could help. ",
    "Just a quick one: ",
    "Not sure how to phrase this but here goes: ",
    "Hi, first time using this. My question: ",
    "Thanks in advance! My question is: ",
    "Please help me with the following: ",
    "I really need help with this one: ",
    "Could you please take a look at this? ",
    "Alright so here's what I need: ",
]

INSTRUCTION_TEMPLATES = [
    "Answer only in bullet points: ",
    "Step by step: ",
    "Be concise: ",
    "Explain like I'm 5: ",
    "In one sentence: ",
    "Give me the short version: ",
    "Please format as a numbered list: ",
    "TL;DR: ",
    "Keep it under 50 words: ",
    "Answer in JSON format: ",
]

MISSING_MODALITY_PHRASES = [
    "As you can see in the table above, ",
    "Referring to the attached image, ",
    "Based on the chart shown earlier, ",
    "Given the data in the spreadsheet, ",
    "Looking at the diagram, ",
    "From the screenshot I shared, ",
    "As shown in my previous message, ",
]

HTML_REMNANTS = [
    ("&amp;", "&amp;amp;"), ("&lt;", "&amp;lt;"), ("&gt;", "&amp;gt;"),
    (" ", "<br>"), ("", "<p>"), ("", "</p>"),
    ("\\n", "\\\\n"), ("\"", "\\\""),
]

UTF8_ANOMALIES = [
    ("\u00a0", " "),   # non-breaking space replacing normal space
    ("\u2018", "'"),   # left single smart quote
    ("\u2019", "'"),   # right single smart quote
    ("\u201c", '"'),   # left double smart quote
    ("\u201d", '"'),   # right double smart quote
    ("\u2013", "-"),   # en dash
    ("\u2014", "-"),   # em dash
    ("\ufeff", ""),    # BOM marker
    ("\u200b", ""),    # zero-width space
]

OCR_CONFUSIONS: dict[str, str] = {
    "l": "1", "1": "l", "O": "0", "0": "O",
    "I": "l", "S": "5", "5": "S", "B": "8",
    "rn": "m", "cl": "d", "vv": "w",
}

METADATA_PREFIXES = [
    "Question 47 from ARC: ",
    "From the GSM8K test set: ",
    "HumanEval problem 12: ",
    "TriviaQA validation sample: ",
    "XSum article ID 38291042: ",
    "SAMSum dialogue #1205: ",
]


def truncated_input(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Cut input mid-sentence from the last 30% of tokens."""
    text: str = sample["input"]
    words = text.split()
    if len(words) < 4:
        return sample
    cut_zone_start = max(1, int(len(words) * 0.7))
    cut_point = rng.integers(cut_zone_start, len(words))
    sample["input"] = " ".join(words[:cut_point])
    return sample


def preamble_injection(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Prepend a conversational opener."""
    preamble = rng.choice(PREAMBLE_TEMPLATES)
    sample["input"] = preamble + sample["input"]
    return sample


def instruction_following(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Prepend a prompt-engineering instruction."""
    instruction = rng.choice(INSTRUCTION_TEMPLATES)
    sample["input"] = instruction + sample["input"]
    return sample


def intra_duplication(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Duplicate the last 20-60% of tokens within the input."""
    text: str = sample["input"]
    words = text.split()
    if len(words) < 5:
        return sample
    dup_frac = rng.uniform(0.2, 0.6)
    dup_start = max(1, len(words) - int(len(words) * dup_frac))
    dup_segment = words[dup_start:]
    sample["input"] = " ".join(words) + " " + " ".join(dup_segment)
    return sample


def missing_modality(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Reference content that does not exist in the input."""
    phrase = rng.choice(MISSING_MODALITY_PHRASES)
    sample["input"] = phrase + sample["input"]
    return sample


def very_long_input(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Pad input by repeating its content to simulate document-paste."""
    text: str = sample["input"]
    repeats = rng.integers(3, 8)
    padding = (" " + text) * repeats
    sample["input"] = text + padding
    return sample


def empty_input(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Replace input with near-empty content."""
    options = ["", " ", ".", "test", " \t ", "\n"]
    sample["input"] = rng.choice(options)
    return sample


def utf8_anomaly(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Inject smart quotes, non-breaking spaces, BOM markers."""
    text: str = sample["input"]
    n_anomalies = rng.integers(1, 4)
    chosen = rng.choice(len(UTF8_ANOMALIES), size=min(n_anomalies, len(UTF8_ANOMALIES)), replace=False)
    for i in chosen:
        replacement, target = UTF8_ANOMALIES[i]
        if target and target in text:
            text = text.replace(target, replacement, 1)
        elif not target:
            pos = rng.integers(0, max(1, len(text)))
            text = text[:pos] + replacement + text[pos:]
    sample["input"] = text
    return sample


def ocr_artifact(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Simulate OCR character confusions (l/1, O/0, etc.)."""
    text: str = sample["input"]
    for original, confused in OCR_CONFUSIONS.items():
        if original in text and rng.random() < 0.4:
            idx = text.find(original)
            text = text[:idx] + confused + text[idx + len(original):]
    sample["input"] = text
    return sample


def html_remnant(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Inject residual HTML entities / tags."""
    text: str = sample["input"]
    n = rng.integers(1, 4)
    chosen = rng.choice(len(HTML_REMNANTS), size=min(n, len(HTML_REMNANTS)), replace=False)
    for i in chosen:
        _, tag = HTML_REMNANTS[i]
        pos = rng.integers(0, max(1, len(text)))
        text = text[:pos] + tag + text[pos:]
    sample["input"] = text
    return sample


def metadata_leakage(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Prepend benchmark provenance metadata."""
    prefix = rng.choice(METADATA_PREFIXES)
    sample["input"] = prefix + sample["input"]
    return sample


STRUCTURAL_PERTURBATIONS: list[tuple[str, callable]] = [
    ("structural.truncation_rate", truncated_input),
    ("structural.preamble_injection_rate", preamble_injection),
    ("structural.instruction_following_rate", instruction_following),
    ("structural.intra_duplication_rate", intra_duplication),
    ("structural.missing_modality_rate", missing_modality),
    ("structural.very_long_input_rate", very_long_input),
    ("structural.empty_input_rate", empty_input),
    ("structural.utf8_anomaly_rate", utf8_anomaly),
    ("structural.ocr_artifact_rate", ocr_artifact),
    ("structural.html_remnant_rate", html_remnant),
    ("structural.metadata_leakage_rate", metadata_leakage),
]
