"""Linguistic noise: typos, misspellings, syntactic/grammatical errors,
casing, punctuation, abbreviations, code-switching."""
from __future__ import annotations

from typing import Any

import numpy as np

from noise_injection.config import GenerationConfig

Sample = dict[str, Any]

KEYBOARD_NEIGHBOURS: dict[str, str] = {
    "a": "sqwz", "b": "vghn", "c": "xdfv", "d": "sfce", "e": "rdws",
    "f": "dgcv", "g": "fhtb", "h": "gjyn", "i": "ukjo", "j": "hkum",
    "k": "jloi", "l": "kop", "m": "njk", "n": "bhjm", "o": "iplk",
    "p": "ol", "q": "wa", "r": "etdf", "s": "adwxz", "t": "rfyg",
    "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu",
    "z": "asx",
}

PHONETIC_MISSPELLINGS: dict[str, str] = {
    "receive": "recieve", "definitely": "definately", "separate": "seperate",
    "accommodate": "accomodate", "occurred": "occured", "necessary": "neccessary",
    "their": "thier", "believe": "beleive", "achieve": "acheive",
    "weird": "wierd", "conscience": "concience", "calendar": "calender",
    "occurrence": "occurence", "privilege": "privelege", "recommend": "reccomend",
    "tomorrow": "tommorow", "beginning": "begining", "embarrass": "embarass",
    "environment": "enviroment", "government": "goverment", "independent": "independant",
    "knowledge": "knowlege", "maintenance": "maintainance", "millennium": "millenium",
    "particular": "paticular", "restaurant": "restaraunt", "successful": "succesful",
    "temperature": "temprature", "unfortunately": "unfortunatly", "whether": "wether",
    "which": "wich", "because": "becuase", "different": "diffrent",
    "people": "poeple", "through": "thru", "would": "woud",
}

ABBREVIATIONS: dict[str, str] = {
    "you": "u", "your": "ur", "are": "r", "before": "b4", "for": "4",
    "to": "2", "too": "2", "going to": "gonna", "want to": "wanna",
    "got to": "gotta", "kind of": "kinda", "sort of": "sorta",
    "please": "pls", "thanks": "thx", "right now": "rn",
    "in my opinion": "imo", "to be honest": "tbh", "by the way": "btw",
    "i don't know": "idk", "as soon as possible": "asap",
    "laughing out loud": "lol", "oh my god": "omg",
}

FOREIGN_FRAGMENTS = [
    "por favor", "s'il vous plaît", "danke schön", "por cierto",
    "en fait", "también", "eigentlich", "comment dire",
    "na verdade", "即是说", "つまり", "사실은",
]

PUNCTUATION_STYLES = [
    "strip_all", "excessive_ellipsis", "multiple_exclamation",
    "no_terminal", "question_marks_everywhere",
]


def _tokenize(text: str) -> list[str]:
    """Whitespace tokenizer that preserves inter-token spacing."""
    tokens: list[str] = []
    buf = ""
    for ch in text:
        if ch == " ":
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(" ")
        else:
            buf += ch
    if buf:
        tokens.append(buf)
    return tokens


def _detokenize(tokens: list[str]) -> str:
    return "".join(tokens)


# ---------------------------------------------------------------------------
# Perturbation functions — all share the signature (Sample, rng, cfg) -> Sample
# ---------------------------------------------------------------------------

def typo(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Damerau-Levenshtein edit-distance 1-2 on random tokens."""
    text: str = sample["input"]
    tokens = _tokenize(text)
    word_indices = [i for i, t in enumerate(tokens) if t.strip()]
    if not word_indices:
        return sample

    n_edits = max(1, int(len(word_indices) * rng.uniform(0.05, 0.15)))
    targets = rng.choice(word_indices, size=min(n_edits, len(word_indices)), replace=False)

    ops = ["transpose", "insert", "delete", "substitute"]
    for idx in targets:
        word = tokens[idx]
        if len(word) < 2:
            continue
        op = rng.choice(ops)
        pos = rng.integers(0, len(word))

        if op == "transpose" and pos < len(word) - 1:
            word = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2:]
        elif op == "insert":
            ch = word[pos].lower()
            neighbour = KEYBOARD_NEIGHBOURS.get(ch, ch)
            word = word[:pos] + rng.choice(list(neighbour)) + word[pos:]
        elif op == "delete" and len(word) > 1:
            word = word[:pos] + word[pos + 1:]
        elif op == "substitute":
            ch = word[pos].lower()
            neighbour = KEYBOARD_NEIGHBOURS.get(ch, ch)
            replacement = rng.choice(list(neighbour))
            word = word[:pos] + replacement + word[pos + 1:]

        tokens[idx] = word

    sample["input"] = _detokenize(tokens)
    return sample


def misspelling(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Phonetic misspellings sampled from a confusion table."""
    text: str = sample["input"]
    lower = text.lower()
    candidates = [(k, v) for k, v in PHONETIC_MISSPELLINGS.items() if k in lower]
    if not candidates:
        return sample

    n = max(1, rng.integers(1, min(4, len(candidates) + 1)))
    chosen = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
    for i in chosen:
        original, replacement = candidates[i]
        start = lower.find(original)
        if start == -1:
            continue
        text = text[:start] + replacement + text[start + len(original):]
        lower = text.lower()

    sample["input"] = text
    return sample


def syntactic_error(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Drop or swap sentence constituents to break syntax."""
    text: str = sample["input"]
    words = text.split()
    if len(words) < 4:
        return sample

    op = rng.choice(["drop_verb", "swap_adjacent", "run_on", "fragment"])

    if op == "drop_verb":
        drop_candidates = ["is", "are", "was", "were", "be", "been", "being",
                           "has", "have", "had", "do", "does", "did", "can",
                           "could", "will", "would", "shall", "should"]
        indices = [i for i, w in enumerate(words) if w.lower() in drop_candidates]
        if indices:
            idx = rng.choice(indices)
            words.pop(idx)
    elif op == "swap_adjacent":
        idx = rng.integers(0, len(words) - 1)
        words[idx], words[idx + 1] = words[idx + 1], words[idx]
    elif op == "run_on":
        mid = len(words) // 2
        if words[mid - 1][-1] in ".!?":
            words[mid - 1] = words[mid - 1][:-1]
        if mid < len(words) and words[mid][0].isupper():
            words[mid] = words[mid][0].lower() + words[mid][1:]
    elif op == "fragment":
        cut = rng.integers(2, max(3, len(words) // 2))
        words = words[:cut]

    sample["input"] = " ".join(words)
    return sample


def grammatical_error(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Wrong tense, missing articles, wrong prepositions, agreement failures."""
    text: str = sample["input"]
    words = text.split()
    if len(words) < 3:
        return sample

    op = rng.choice(["drop_article", "wrong_preposition", "agreement", "tense"])

    articles = {"a", "an", "the"}
    prepositions = ["in", "on", "at", "by", "for", "with", "to", "from", "of"]
    tense_swaps = {
        "is": "are", "are": "is", "was": "were", "were": "was",
        "has": "have", "have": "has", "does": "do", "do": "does",
    }

    if op == "drop_article":
        indices = [i for i, w in enumerate(words) if w.lower() in articles]
        if indices:
            words.pop(rng.choice(indices))
    elif op == "wrong_preposition":
        indices = [i for i, w in enumerate(words) if w.lower() in prepositions]
        if indices:
            idx = rng.choice(indices)
            replacement = rng.choice([p for p in prepositions if p != words[idx].lower()])
            words[idx] = replacement
    elif op == "agreement":
        indices = [i for i, w in enumerate(words) if w.lower() in tense_swaps]
        if indices:
            idx = rng.choice(indices)
            words[idx] = tense_swaps[words[idx].lower()]
    elif op == "tense":
        for i, w in enumerate(words):
            if w.endswith("ed") and len(w) > 4:
                words[i] = w[:-2]
                break

    sample["input"] = " ".join(words)
    return sample


def casing_error(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Mutually exclusive casing style per input."""
    text: str = sample["input"]
    style = rng.choice(["all_lower", "all_upper", "random_caps"])

    if style == "all_lower":
        text = text.lower()
    elif style == "all_upper":
        text = text.upper()
    elif style == "random_caps":
        text = "".join(
            ch.upper() if rng.random() < 0.3 else ch.lower()
            for ch in text
        )

    sample["input"] = text
    return sample


def punctuation_abuse(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Apply an aberrant punctuation style."""
    text: str = sample["input"]
    style = rng.choice(PUNCTUATION_STYLES)

    if style == "strip_all":
        text = "".join(ch for ch in text if ch.isalnum() or ch.isspace())
    elif style == "excessive_ellipsis":
        for p in ".!?":
            text = text.replace(p, "..." * rng.integers(2, 5))
    elif style == "multiple_exclamation":
        for p in ".!?":
            text = text.replace(p, "!" * rng.integers(2, 6))
    elif style == "no_terminal":
        text = text.rstrip(".!?")
    elif style == "question_marks_everywhere":
        for p in ".!":
            text = text.replace(p, "?")

    sample["input"] = text
    return sample


def abbreviation(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Substitute common words with abbreviations/slang."""
    text: str = sample["input"]
    lower = text.lower()
    candidates = [(k, v) for k, v in ABBREVIATIONS.items() if f" {k} " in f" {lower} "]
    if not candidates:
        return sample

    n = max(1, rng.integers(1, min(4, len(candidates) + 1)))
    chosen = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
    for i in chosen:
        original, replacement = candidates[i]
        idx = lower.find(original)
        if idx == -1:
            continue
        text = text[:idx] + replacement + text[idx + len(original):]
        lower = text.lower()

    sample["input"] = text
    return sample


def code_switching(sample: Sample, rng: np.random.Generator, cfg: GenerationConfig) -> Sample:
    """Insert a foreign-language fragment at a clause boundary."""
    text: str = sample["input"]
    fragment = rng.choice(FOREIGN_FRAGMENTS)

    boundaries = [i for i, ch in enumerate(text) if ch in ",;—–-"]
    if boundaries:
        pos = rng.choice(boundaries)
        text = text[:pos + 1] + " " + fragment + " " + text[pos + 1:].lstrip()
    else:
        text = fragment + ", " + text

    sample["input"] = text
    return sample


# Registry: (config_rate_path, perturbation_fn)
LINGUISTIC_PERTURBATIONS: list[tuple[str, callable]] = [
    ("linguistic.typo_rate", typo),
    ("linguistic.misspelling_rate", misspelling),
    ("linguistic.syntactic_error_rate", syntactic_error),
    ("linguistic.grammatical_error_rate", grammatical_error),
    ("linguistic.casing_error_rate", casing_error),
    ("linguistic.punctuation_abuse_rate", punctuation_abuse),
    ("linguistic.abbreviation_rate", abbreviation),
    ("linguistic.code_switching_rate", code_switching),
]
