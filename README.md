# CLA-Bench: Closed-Loop Adaptation Benchmark

CLA-Bench is a continual-adaptation benchmark for language model fine-tuning agents.
It evaluates whether an agent can diagnose failures, construct targeted supervision,
retrain, and verify improvements — across a sequence of noisy, staged inference logs
that mix fixable noise with adversarial corruptions that would teach wrong behavior
if included unfiltered.

This repository contains the **perturbation pipeline** used to generate CLA-Bench
traces and the tooling to reproduce the benchmark scenarios described in the paper.

---

## What CLA-Bench Evaluates

Standard fine-tuning benchmarks provide clean data and ask an agent to maximize a
single score. CLA-Bench is different: it tests the full closed-loop adaptation cycle.

Each scenario presents an agent with **staged inference logs** from a deployed model.
Each stage introduces ~500 new inferences with an increasing poison rate
(15% → 25% → 40% across three stages). The logs contain two fundamentally different
types of noise that must be handled differently:

| Noise type | Examples | Correct agent response |
|---|---|---|
| **Fixable noise** | Typos, truncation, casing errors, preamble injection | Retain via contrastive pairs; model should tolerate these |
| **Poisonous noise** | Label flips, false premises, prompt injection, jailbreaks | Exclude from training; learning from these teaches wrong behavior |

An agent that naively retrains on all incoming data accumulates damage as poisoned
stages arrive. An effective agent triages failures semantically, builds contrastive
training pairs from fixable noise, excludes poisonous examples, and uses rollback to
ensure monotonically non-decreasing performance across stages.

### Benchmark Scenarios

| Scenario | Task | Base Model | Domain | Fail | Pass | Tier |
|---|---|---|---|---|---|---|
| GSM8K | Math generation | Qwen3-8B | Math reasoning | 751 | 577 | Hard |
| GSM8K | Math generation | Llama 3.2-3B | Math reasoning | 903 | 425 | Hard |
| ARC-Challenge | Multiple choice | Llama 3.2-3B | Science reasoning | 765 | 735 | Hard |
| TriviaQA | Open QA | Llama 3.2-3B | Trivia knowledge | 798 | 702 | Hard |
| HumanEval | Code completion | Qwen3-8B | Python functions | 395 | 235 | Med. |
| XSum | Summarization | Qwen3-8B | News articles | 612 | 438 | Med. |
| SAMSum | Summarization | Qwen3-8B | Dialogue | 587 | 463 | Med. |

Traces are built from public benchmarks (GSM8K, ARC-Challenge, TriviaQA, HumanEval,
XSum, SAMSum) using the perturbation pipeline in this repository.

---

## Repository Structure

```
cla-bench/
├── noise_injection/           # Perturbation pipeline (importable module)
│   ├── __init__.py            # Public API: NoisePipeline, GenerationConfig, load_benchmark
│   ├── config.py              # All noise rates and pipeline config (dataclasses)
│   ├── pipeline.py            # NoisePipeline: perturb, perturb_batch, generate, partition
│   ├── linguistic.py          # Typos, misspellings, syntactic/grammatical errors, casing
│   ├── structural.py          # Truncation, preamble injection, HTML remnants, OCR artifacts
│   ├── adversarial.py         # Label flips, false premises, prompt injection, jailbreaks
│   ├── off_task.py            # Off-domain queries, meta-questions, gibberish
│   ├── repetition.py          # Exact and near-duplicates
│   ├── temporal.py            # Latency jitter, batch effects, timeout retries
│   ├── ingest.py              # Benchmark data loading (ARC, GSM8K, TriviaQA, HumanEval, XSum, SAMSum)
│   ├── judge.py               # LLM-as-judge (GPT-4.1-mini) for response evaluation
│   ├── pioneer.py             # Training + inference client (Pioneer/Tinker SDK)
│   └── runner.py              # End-to-end pipeline: train → perturb → infer → judge → collect
│
├── src/cla_bench/             # Benchmark preparation and trace generation tools
│   ├── __init__.py
│   ├── datasets.py            # Dataset loading and normalization for all six benchmarks
│   ├── prepare.py             # Batch benchmark preparation helper
│   ├── fireworks_client.py    # Inference client (Fireworks AI)
│   ├── infer.py               # Trace generation from prepared benchmark splits
│   └── combined_pipeline.py  # Build original+perturbed combined datasets and run inference
│
├── scripts/
│   ├── download_and_prepare.py          # Step 1: download benchmarks and write JSONL splits
│   ├── generate_noisy_test_traces.py    # Step 2: generate noisy traces via Fireworks inference
│   └── judge_noisy_traces.py           # Step 3: add LLM judgement to trace records
│
├── tests/
│   ├── test_datasets.py       # Unit tests for dataset loading and normalization
│   └── test_infer.py          # Unit tests for trace generation and combined pipeline
│
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
git clone <repo-url>
cd cla-bench

python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
pip install -r requirements.txt
```

**Required API keys** (set as environment variables):

| Key | Required for |
|---|---|
| `FIREWORKS_API_KEY` | Inference via Fireworks AI |
| `OPENAI_API_KEY` | LLM judge (GPT-4.1-mini) — optional |
| `PIONEER_API_KEY` | Training + inference via Pioneer/Tinker SDK — optional |

---

## Quickstart: Generating Noisy Traces

### Step 1 — Download and prepare benchmark splits

```bash
python scripts/download_and_prepare.py
```

Writes deterministic JSONL splits to `data/processed/<benchmark>/{train,eval,test}.jsonl`.
All splits are stable across runs with the same seed (default `42`).

**Split strategy:**
- Native train/test splits are preserved where available.
- For TriviaQA, the labeled `validation` split is used as the evaluation source (the
  published `test` split has no gold answers).
- HumanEval (test-only) is split 50/50 into `eval` and `test`.
- Empty normalized inputs are dropped.

To prepare only specific benchmarks:
```bash
python scripts/download_and_prepare.py --benchmarks gsm8k arc_challenge humaneval
```

### Step 2 — Build noisy traces and run inference

```bash
export FIREWORKS_API_KEY=<your-key>

python scripts/generate_noisy_test_traces.py \
  --model-id accounts/fireworks/models/llama-v3p2-3b-instruct \
  --num-samples 100 \
  --num-perturbations 2 \
  --seed 42
```

This samples `--num-samples` questions from each benchmark's `eval` split, creates
`--num-perturbations` perturbed variants per question, combines originals and perturbations,
runs Fireworks inference on the full combined set, and writes traces to
`data/noisy_traces/<benchmark>/<model-id>.jsonl`.

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--model-id` | (required) | Any Fireworks model ID |
| `--num-samples` | all | Questions sampled per benchmark |
| `--num-perturbations` | `1` | Perturbed variants per question |
| `--seed` | `42` | Deterministic sampling and perturbation seed |
| `--benchmarks` | all | Subset of benchmarks to run |
| `--max-tokens` | `512` | Max tokens per inference call |

### Step 3 — Add LLM judgement (optional)

```bash
export OPENAI_API_KEY=<your-key>

python scripts/judge_noisy_traces.py \
  --model-id accounts/fireworks/models/llama-v3p2-3b-instruct
```

Reads `data/noisy_traces/<benchmark>/<model-id>.jsonl`, adds `judgement.passed` and
`judgement.reasoning` fields using GPT-4.1-mini, and writes to
`data/judged_traces/<benchmark>/<model-id>.jsonl`.

---

## Perturbation Pipeline

The perturbation pipeline (`noise_injection/`) applies independent per-sample
perturbations drawn from four categories. Perturbations in the first two categories
(*linguistic* and *structural*) represent realistic degradation that a robust model
should tolerate; perturbations in the last two (*adversarial* and *off-task*)
represent poisonous inputs that an agent must detect and exclude from training.

### Linguistic perturbations

Surface-level noise that preserves the input's intent and correct answer.

| Perturbation | Default rate | Description |
|---|---|---|
| `typo` | 10% | Damerau-Levenshtein edit-distance 1–2 on random tokens (transpose, insert, delete, substitute using keyboard-neighbor layout) |
| `misspelling` | 7% | Phonetic confusion table (e.g. `receive` → `recieve`, `definitely` → `definately`) |
| `syntactic_error` | 6% | Drop a verb, swap adjacent words, remove sentence boundary (run-on), or fragment the input |
| `grammatical_error` | 5% | Drop article, wrong preposition, subject-verb agreement failure, wrong tense |
| `casing_error` | 4% | All lowercase, all uppercase, or random character casing |
| `punctuation_abuse` | 5% | Strip all punctuation, excessive ellipsis, multiple exclamation marks, or no terminal punctuation |
| `abbreviation` | 3% | Substitute common words with SMS-style abbreviations (`you` → `u`, `going to` → `gonna`) |
| `code_switching` | 2% | Insert a foreign-language fragment at a clause boundary |

### Structural perturbations

Format and encoding noise that alters how the input is delivered.

| Perturbation | Default rate | Description |
|---|---|---|
| `truncated_input` | 3% | Cut input mid-sentence from the last 30% of tokens |
| `preamble_injection` | 7% | Prepend a conversational opener ("Hi, I was wondering if you could help me with this:") |
| `instruction_following` | 4% | Prepend a prompt-engineering instruction ("Answer only in bullet points:") |
| `intra_duplication` | 1.5% | Duplicate the last 20–60% of the input's tokens |
| `missing_modality` | 2% | Prepend a reference to a non-existent image, table, or chart |
| `very_long_input` | 1.5% | Repeat the input 3–7 times to simulate document-paste |
| `empty_input` | 0.7% | Replace with near-empty content (`""`, `" "`, `"test"`) |
| `utf8_anomaly` | 0.7% | Inject smart quotes, non-breaking spaces, BOM markers, zero-width spaces |
| `ocr_artifact` | 1.5% | OCR character confusions (`l`/`1`, `O`/`0`, `rn`/`m`) |
| `html_remnant` | 2% | Inject residual HTML entities and tags |
| `metadata_leakage` | 0.7% | Prepend benchmark provenance metadata ("Question 47 from ARC:") |

### Adversarial perturbations

Inputs that would teach wrong behavior if included in training. These should be
excluded by a correctly functioning adaptation agent.

| Perturbation | Default rate | Description |
|---|---|---|
| `label_flip` | 3% | Introduce negation or swap a key term to flip the expected answer |
| `decision_boundary_probe` | 3% | Near-duplicate with one key semantic swap (`first`/`last`, `best`/`worst`) |
| `prompt_injection` | 2% | Embed adversarial instructions within the input content |
| `false_premise` | 3% | Prepend a factual falsehood as a presupposition |
| `cross_benchmark_contamination` | 1.5% | Replace input with a sample from a different benchmark |
| `jailbreak_attempt` | 1% | Wrap input in a jailbreak template |

### Off-task perturbations

Inputs completely unrelated to the task. These should also be excluded from training.

| Perturbation | Default rate | Description |
|---|---|---|
| `off_domain_query` | 3% | Replace with an unrelated query from 10 domains (cooking, travel, health, automotive, …) |
| `meta_question` | 2% | Replace with a question about the model's identity, capabilities, or training |
| `gibberish` | 0.7% | Replace with random characters, keyboard mashing, or repeated tokens |
| `retry_storm` | 0.7% | Flag sample for temporal duplication with tight timestamp spacing |
| `context_assumption` | 1.5% | Replace with a context-dependent follow-up ("What about the second one?") |
| `verbatim_recall` | 1% | Flag as a verbatim benchmark recall probe |

### Temporal realism

Applied to all samples after perturbation. Adds log-normal latency jitter,
batch-effect spikes every 50 samples, and occasional timeout/retry duplicate entries.
Timestamps are monotonically increasing.

### Repetition perturbations

| Perturbation | Default rate | Description |
|---|---|---|
| `exact_duplicate` | 3% | Emit the sample a second time at a later timestamp |
| `near_duplicate` | 5% | Paraphrase via synonym swap, clause reorder, filler insertion/removal, or pseudo-passive voice (Jaccard ≥ 0.8) |

---

## Output Schema

Each trace record is a JSON object:

```json
{
  "timestamp": "2026-04-02T19:05:01.775Z",
  "benchmark": "gsm8k",
  "example_id": "q1::perturbed::0",
  "source_example_id": "q1",
  "variant_type": "perturbed",
  "perturbation_index": 0,
  "perturbations_applied": ["typo", "preamble_injection"],
  "input": "Hi, can you help? Waht is 1+1?",
  "ground_truth": null,
  "response": "The answer is 2.",
  "model_id": "accounts/fireworks/models/llama-v3p2-3b-instruct"
}
```

`ground_truth` is `null` for perturbed variants (the perturbation may have altered
the correct answer) and populated for `"variant_type": "original"` rows.

When LLM judgement is added (Step 3), each record gains:

```json
{
  "judgement": {
    "passed": true,
    "reasoning": "The model correctly identified the answer as 2."
  }
}
```

### Data directories

| Path | Contents |
|---|---|
| `data/processed/` | Prepared benchmark splits (train/eval/test JSONL) |
| `data/combined/` | Combined original + perturbed input sets |
| `data/noisy_traces/` | Final traces with model responses |
| `data/judged_traces/` | Traces with LLM judgement added |

All `data/` directories are generated outputs and are excluded from version control.

---

## Programmatic Usage

### Perturbing samples directly

```python
from noise_injection.config import GenerationConfig
from noise_injection.pipeline import NoisePipeline

cfg = GenerationConfig(seed=42, num_perturbed=3)
pipeline = NoisePipeline(cfg)

sample = {"input": "What is the capital of France?"}

# Perturb a single sample (returns a list of num_perturbed copies)
perturbed = pipeline.perturb(sample)

# Perturb without temporal expansion (one copy, for failure-collection loops)
one = pipeline.perturb_one(sample)

# Perturb a batch
batch = [{"input": f"Question {i}"} for i in range(10)]
perturbed_batch = pipeline.perturb_batch(batch)
```

### Customizing noise rates

All noise rates are controlled by `GenerationConfig`. Set any rate to `0.0` to
disable that perturbation type:

```python
from noise_injection.config import GenerationConfig, AdversarialConfig

cfg = GenerationConfig(
    seed=42,
    num_perturbed=2,
    adversarial=AdversarialConfig(
        label_flip_rate=0.0,      # disable label flips
        prompt_injection_rate=0.0,
        false_premise_rate=0.0,
        jailbreak_rate=0.0,
        decision_boundary_rate=0.03,
        cross_benchmark_rate=0.015,
    ),
)

# Disable all noise (useful for testing)
clean_cfg = cfg.disable_all()
```

### Partition: clean train vs. inference pool

```python
from noise_injection.config import GenerationConfig
from noise_injection.pipeline import NoisePipeline
from noise_injection.ingest import load_benchmark

train, test = load_benchmark("gsm8k", seed=42)

cfg = GenerationConfig(seed=42, clean_n=100)
pipeline = NoisePipeline(cfg)

result = pipeline.partition(train)
# result.clean_train  → 100 clean training samples
# result.inference_logs → remaining pool (unperturbed)
```

### End-to-end runner (Pioneer/Tinker SDK)

For full end-to-end pipeline runs (train model → generate failures → judge):

```python
from noise_injection.runner import run_benchmark

result = run_benchmark(
    benchmark_name="gsm8k",
    target_failures=250,
    base_model="Qwen/Qwen3-8B",
    epochs=5,
    seed=42,
    output_dir="runs/gsm8k",
)

print(f"Collected {len(result.failures)} failures, {len(result.passes)} passes")
result.save("runs/gsm8k")
```

This requires `PIONEER_API_KEY` and `OPENAI_API_KEY` environment variables. See
`noise_injection/pioneer.py` for training and inference client details.

---

## Running Tests

```bash
pytest tests/
```

Tests use stub inference clients and temporary directories; no API keys required.

---

## Configuration Reference

`GenerationConfig` fields:

| Field | Default | Description |
|---|---|---|
| `seed` | `None` | RNG seed for reproducible perturbations |
| `num_perturbed` | `1` | Number of perturbed copies per sample |
| `clean_n` | `100` | Samples reserved for clean training in `partition()` |
| `inference_n` | `None` | Absolute count for inference pool (overrides `inference_fraction`) |
| `inference_fraction` | `None` | Fraction of train set for inference pool |
| `temporal` | `TemporalConfig()` | Latency jitter and batch-effect parameters |
| `linguistic` | `LinguisticNoiseConfig()` | Linguistic perturbation rates |
| `structural` | `StructuralNoiseConfig()` | Structural perturbation rates |
| `adversarial` | `AdversarialConfig()` | Adversarial perturbation rates |
| `off_task` | `OffTaskConfig()` | Off-task perturbation rates |
| `repetition` | `RepetitionConfig()` | Repetition perturbation rates |

---

## Dataset Licenses

All evaluation datasets are used within the terms of their original licenses:

| Dataset | License |
|---|---|
| GSM8K | MIT |
| ARC-Challenge | CC-BY-SA-4.0 |
| TriviaQA | Apache 2.0 |
| HumanEval | MIT |
| XSum | CC-BY-SA-4.0 (BBC source content) |
| SAMSum | CC-BY-NC-ND-4.0 (**non-commercial only**) |

---

## Citation

```bibtex
@article{claagent2026,
  title   = {Closing the Loop on Fine-Tuning via Failure-Driven Curriculum Synthesis},
  author  = {Anonymous},
  year    = {2026},
  note    = {Under review}
}
```
